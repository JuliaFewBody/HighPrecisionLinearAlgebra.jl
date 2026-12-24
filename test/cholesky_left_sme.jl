# Left-looking residue Cholesky with SME residue products (`chol_lower_crt_left!(A; sme=true)`,
# src/factor/cholesky_left_sme.jl): the same bits as the dgemm path (`sme=false`), which makes the same exact integer
# sums with other primes. Without SME (other CPUs, HPLA_SME=0) only the fallback is checked.

HighPrecisionLinearAlgebra._WIDE[] = false      # the dgemm path with its own rounding of the panels, which the SME path shares
@testset "left-looking residue Cholesky: SME products (same bits as dgemm)" begin
    same(x::MultiFloat, y::MultiFloat) = x._limbs === y._limbs
    same(x::BigFloat, y::BigFloat) = isequal(x, y) && precision(x) == precision(y)
    lower_same(L1, L2) = all(same(L1[i, j], L2[i, j]) for j in 1:size(L1, 1) for i in j:size(L1, 1))
    function spd(U, M; graded=false)              # 2I + R, R symmetric in (−1, 1)/M; graded: D(2I + R)D, D = 2^(−30:30)
        d = [graded ? U(2.0^rand(-30:30)) : one(U) for _ in 1:M]
        S = Matrix{U}(undef, M, M)
        for j in 1:M, i in j:M
            v = (i == j ? U(2) : U(2rand(BigFloat) - 1) / M) * d[i] * d[j]
            S[i, j] = v; S[j, i] = U(v)
        end
        S
    end
    pair(A; kw...) = (L1 = fresh(A); r1 = chol_lower_crt_left!(L1; ifma=false, sme=false, kw...);
                      L2 = fresh(A); r2 = chol_lower_crt_left!(L2; ifma=false, sme=true, kw...); (r1, r2, L1, L2))
    if !has_sme()
        A = spd(Float64x2, 40)
        @test_throws ArgumentError chol_lower_crt_left!(fresh(A); ifma=false, sme=true)
        L = fresh(A); @test chol_lower_crt_left!(L; nb=16, ifma=false)
    else
        for (U, prec) in ((Float64x2, 0), (Float64x3, 0), (Float64x4, 0), (BigFloat, 212), (BigFloat, 512))
            setprecision(BigFloat, prec > 0 ? prec : precision(BigFloat)) do
                for M in (1, 7, 100, 300), nb in (M < 100 ? (4, 64) : (24, 64, 100)),
                    graded in (M == 300 ? (false, true) : (false,))     # 13 pairs per type
                    r1, r2, L1, L2 = pair(spd(U, M; graded); nb)
                    @test r1 && r2
                    @test lower_same(L1, L2)
                end
                H = spd(U, 300); H[201, 200] = H[200, 201] = 3              # not positive definite at column 201
                r1, r2 = pair(H; nb=64)
                @test !r1 && !r2
            end
        end
        setprecision(BigFloat, 212) do
            M = 260
            for U in (BigFloat, Float64x2), m in (37, 150)                 # restart: m is not a multiple of 4, 8 or nb
                A = spd(U, M; graded=true)
                Lm = fresh(A[1:m, 1:m]); @test chol_lower_crt_left!(Lm; nb=64, ifma=false, sme=false)
                B = fresh(A); copy_leading!(B, Lm)
                r1, r2, L1, L2 = pair(B; nb=64, done=m)
                @test r1 && r2
                @test lower_same(L1, L2)
                U === BigFloat || continue
                Pm = SymPacked(A[1:m, 1:m]); @test chol_lower_crt_left!(Pm; nb=64, ifma=false, sme=false)
                P1 = SymPacked(A); copy_leading!(P1, Pm); @test chol_lower_crt_left!(P1; nb=64, ifma=false, sme=false, done=m)
                P2 = SymPacked(A); copy_leading!(P2, Pm); @test chol_lower_crt_left!(P2; nb=64, ifma=false, sme=true, done=m)
                @test lower_same(P1, P2)
            end
            A = spd(BigFloat, 300)
            P = SymPacked(A); @test chol_lower_crt_left!(P; nb=64, ifma=false, sme=true)   # SymPacked
            L = fresh(A); @test chol_lower_crt_left!(L; nb=64, ifma=false, sme=false)
            @test lower_same(P, L)
            t = Dict{Symbol,Float64}(); L2 = fresh(A)                                         # phases
            @test chol_lower_crt_left!(L2; nb=64, ifma=false, sme=true, times=t)
            @test issubset((:products, :products_panel, :reconstruction, :panel, :residues), keys(t)) && all(>=(0), values(t))
            @test lower_same(L2, L)
            withenv("HPLA_SME" => "0") do                                                    # the dgemm path, also by default
                @test !has_sme()
                L3 = fresh(A); @test chol_lower_crt_left!(L3; nb=64, ifma=false); @test lower_same(L3, L)
                @test_throws ArgumentError chol_lower_crt_left!(fresh(A); ifma=false, sme=true)
            end
            has_ifma() || @test_throws ArgumentError chol_lower_crt_left!(fresh(A); ifma=true, sme=true)   # IFMA first
        end
        # the residue words with the primes outside the rows (`_SL_RES_PRIME_OUTER`) or inside, or one Int16 at a time (`_SL_RES_WORDS`): the same bits
        # (190 rows: a last block and tile in part)
        H = HighPrecisionLinearAlgebra
        for (U, M, nb) in ((Float64x2, 190, 16), (Float64x4, 190, 24), (BigFloat, 130, 16))
            A = setprecision(() -> spd(U, M), BigFloat, 212)
            Ls = map(0:2) do d
                H._SL_RES_WORDS[] = d > 0; H._SL_RES_PRIME_OUTER[] = d > 1
                L = fresh(A)
                try @test chol_lower_crt_left!(L; nb, ifma=false, sme=true)
                finally H._SL_RES_WORDS[] = true; H._SL_RES_PRIME_OUTER[] = true end
                L
            end
            @test lower_same(Ls[1], Ls[3]) && lower_same(Ls[2], Ls[3])
        end
        # jobs whose last B panel has ≤ 8 used columns computed and stored as half panels (`_CH_SME_HALF`): the same bits
        # (P′ and P″ of the sub-panels of 8; nb not a multiple of 16 for the panel products; 190 rows; a restart)
        function same_half(A; nb, done=0)
            Ls = map((false, true)) do d
                H._CH_SME_HALF[] = d
                L = fresh(A)
                try @test chol_lower_crt_left!(L; nb, ifma=false, sme=true, done) finally H._CH_SME_HALF[] = true end
                L
            end
            @test lower_same(Ls[1], Ls[2])
        end
        same_half(spd(Float64x2, 200); nb=48)
        same_half(spd(Float64x4, 190; graded=true); nb=40)
        same_half(spd(Float64x4, 230); nb=24)
        setprecision(BigFloat, 212) do
            same_half(spd(BigFloat, 170); nb=32)
            A = spd(BigFloat, 150; graded=true)
            Lm = fresh(A[1:37, 1:37]); @test chol_lower_crt_left!(Lm; nb=64, ifma=false, sme=false)
            B = fresh(A); copy_leading!(B, Lm); same_half(B; nb=56, done=37)
        end
        # `_smod16_w` and `_smod16` + `unsafe_trunc` per lane: the same word, on integers
        # up to 2^52, x·pinv near half integers, |x| near p/2 and signed zeros, for the SME primes
        let rng = Xoshiro(2358), ps = Float64.(H._crt_primes(16, 1200)), V = NTuple{4,VecElement{Float64}}
            lane(p) = (k = rand(rng, 1:4); k == 1 ? Float64(rand(rng, -(Int64(2)^52 - 1):(Int64(2)^52 - 1))) :
                       k == 2 ? round((rand(rng, -2^30:2^30) + 0.5) * p + rand(rng, -1:1)) :
                       k == 3 ? rand(rng, (-1, 1)) * (p + rand(rng, -3:2:3)) / 2 : rand(rng, (-0.0, 0.0, p, -3p)))
            nbad = 0
            for p in ps, _ in 1:1000
                x = ntuple(_ -> lane(p), 4); s = ntuple(_ -> rand(rng, (-1.0, 1.0)), 4)
                ref = mapreduce(h -> UInt64(reinterpret(UInt16, unsafe_trunc(Int16, s[h] * H._smod16(x[h], p, 1 / p)))) << 16(h - 1),
                                |, 1:4)
                xv = V(VecElement.(x)); sv = V(VecElement.(s))
                nbad += H._smod16_w(xv, sv, p, 1 / p) != ref
            end
            @test nbad == 0
        end
    end
end
HighPrecisionLinearAlgebra._WIDE[] = true
