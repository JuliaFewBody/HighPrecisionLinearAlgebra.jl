# Products, LU and QR on WideFloats digits, against plain loops in much higher precision; inputs with few bits, zeros and
# widely different sizes included
using WideFloats
const HWP = HighPrecisionLinearAlgebra
_ex(x::MultiFloat) = sum(BigFloat, x._limbs)
_ex(x) = BigFloat(x; precision=precision(x))
function _loops(A, B)
    C = Matrix{BigFloat}(undef, size(A, 1), size(B, 2))
    Threads.@threads for j in axes(B, 2)
        for i in axes(A, 1)
            s = big(0.0); for k in axes(A, 2); iszero(A[i, k]) || iszero(B[k, j]) || (s += A[i, k] * B[k, j]); end
            C[i, j] = s
        end
    end
    C
end
_rn(T, m, n, s) = T.(randn(MersenneTwister(s), m, n)) ./ 3
_high(f) = setprecision(f, BigFloat, 2400)

@testset "wide: products, $T $bits" for (T, bits) in ((Float64x3, 159), (Float64x4, 208), (BigFloat, 256), (BigFloat, 512), (BigFloat, 1024))
    setprecision(BigFloat, bits) do
        eye(n) = T.(Matrix(1.0I, n, n)); u = _high(() -> big(2.0)^-bits)
        function relerr(C, C0, A, B, sg)
            _high() do
                a, b, c0 = _ex.(A), _ex.(B), _ex.(C0); R = c0 .+ sg .* _loops(a, b)
                na = [norm(a[i, :]) for i in axes(a, 1)]; nb = [norm(b[:, j]) for j in axes(b, 2)]
                Float64(maximum(iszero(R[i, j] - _ex(C[i, j])) ? big(0.0) : abs(R[i, j] - _ex(C[i, j])) / (na[i] * nb[j] + abs(c0[i, j])) for i in axes(R, 1), j in axes(R, 2)) / u)
            end
        end
        n = 41; D = [T(2.0)^(-6max(i, j) * (i != j)) for i in 1:n, j in 1:n]
        cases = Any[(_rn(T, m, k, 1), _rn(T, k, c, 2)) for (m, k, c) in ((40, 33, 25), (9, 3, 50), (33, 1, 33), (64, 150, 20), (130, 32, 10))]
        push!(cases, (eye(n), _rn(T, n, n, 3)), (_rn(T, n, n, 3), eye(n)), (eye(n), eye(n)), (T.(rand(MersenneTwister(4), -9:9, n, n)), _rn(T, n, n, 5)),
              (_rn(T, n, n, 5), T.(rand(MersenneTwister(4), -9:9, n, n))), (T.(rand(MersenneTwister(4), -9:9, n, n)), T.(rand(MersenneTwister(6), n, n))),
              (_rn(T, n, n, 7) .* D, _rn(T, n, n, 8) .* D), (tril(_rn(T, n, n, 9)), triu(_rn(T, n, n, 10))), (_rn(T, n, n, 11) .* [i in (3, 20) || j == 5 ? 0 : 1 for i in 1:n, j in 1:n], eye(n)),
              (_rn(T, n, n, 12) .* [T(2.0)^(20i - 400) for i in 1:n, j in 1:n], eye(n) .* T(2.0)^300))
        for (A, B) in cases, sub in (false, true)
            C0 = _rn(T, size(A, 1), size(B, 2), 13) .* T(2.0)^-3; C = fresh(C0); gemm_ozaki!(C, A, B; sub, backend=:blas)
            @test relerr(C, C0, A, B, sub ? -1 : 1) < 16
        end
        @test T !== BigFloat || eye(n) * cases[6][2] == cases[6][2]     # (Float64xN may hold more bits than its precision)
    end
end

@testset "wide: LU and QR, $T $bits" for (T, bits) in ((Float64x3, 159), (Float64x4, 208), (BigFloat, 256), (BigFloat, 512))
    setprecision(BigFloat, bits) do
        u = _high(() -> big(2.0)^-bits); n = 110; G = _rn(T, n, n, 21)
        mats = Any["random" => G, "tall" => _rn(T, 150, 100, 22), "wide" => _rn(T, 100, 140, 23), "integers" => T.(rand(MersenneTwister(24), -9:9, n, n)),
                   "graded rows" => G .* [T(2.0)^(-4i) for i in 1:n, j in 1:n], "graded columns" => G .* [T(2.0)^(3j - 200) for i in 1:n, j in 1:n],
                   "banded" => G .* [abs(i - j) <= 3 for i in 1:n, j in 1:n], "nearly equal columns" => G[:, 1] .+ G .* T(2.0)^-60]
        for (name, A) in mats
            m, c = size(A); k = min(m, c); na = _high(() -> norm(_ex.(A)))
            F = lu(fresh(A); check=false)
            @test issuccess(F)
            _high() do
                R = _loops(_ex.(Matrix(F.L)), _ex.(Matrix(F.U))) - _ex.(A)[F.p, :]
                @test norm(R) / na / u < 400
                @test all(abs(_ex(x)) <= 1 + 4u for x in F.L)
            end
            m >= c || continue
            B = fresh(A); Tm = HWP._bf_inside(() -> qr_ozaki!(B))
            _high() do
                nb = size(Tm, 1); E = _ex.(B); Tb = _ex.(Tm); Q = [BigFloat(i == j) for i in 1:m, j in 1:m]; o = 0.0
                for k1 in 1:nb:k
                    r = k1:min(k1 + nb - 1, k); V = [i > j ? E[i, j] : BigFloat(i == j) for i in 1:m, j in r]
                    Q -= _loops(_loops(_loops(Q, V), triu(Tb[1:length(r), r])), permutedims(V))
                end
                R = _loops(Q[:, 1:k], triu(E[1:k, :])) - _ex.(A)
                @test maximum(norm(R[:, j]) / norm(_ex.(A[:, j])) for j in 1:c) / u < 400
                @test norm(_loops(permutedims(Q), Q) - I) / u < 2000
            end
        end
        # an exactly singular matrix, and a zero column
        S = T.(rand(MersenneTwister(25), -3:3, n, n)); S[:, 60] = S[:, 59]; F = lu(fresh(S); check=false)
        w = HWP._WIDE_LU[]; HWP._WIDE_LU[] = false; F0 = lu(fresh(S); check=false); HWP._WIDE_LU[] = w
        @test F.info == F0.info || (F.info == 0) || (F0.info == 0)
        Z = fresh(G); for i in 1:n; Z[i, 1] = zero(G[1]); end
        @test lu(Z; check=false).info == 1
    end
end

@testset "wide: products and LU of $T matrices without a copy" for T in (Wide256, Wide512)
    ex(x) = BigFloat(x; precision=2precision(T)); u = big(2.0)^-precision(T); old(f) = (HWP._WIDE_GEMM[] = HWP._WIDE_LU[] = false; try f() finally HWP._WIDE_GEMM[] = HWP._WIDE_LU[] = true end)
    for (m, k, n) in ((60, 50, 70), (130, 96, 40))
        A, B, C0 = _rn(T, m, k, 1), _rn(T, k, n, 2), _rn(T, m, n, 3)
        for sub in (false, true)
            C = copy(C0); gemm_ozaki!(C, A, B; sub); R = _high(() -> ex.(C0) + (sub ? -1 : 1) * _loops(ex.(A), ex.(B)))
            @test maximum(abs, ex.(C) - R) < 100u && maximum(abs, ex.(C) - ex.(old(() -> gemm_ozaki!(copy(C0), A, B; sub)))) < 100u
        end
        @test_throws ArgumentError gemm_ozaki!(A, A, _rn(T, k, k, 4)); @test_throws ArgumentError old(() -> gemm_ozaki!(A, A, _rn(T, k, k, 4)))
    end
    for (m, n) in ((120, 120), (150, 100), (100, 130))
        A = _rn(T, m, n, 5); F = lu(A); F0 = old(() -> lu(A))
        @test F.p == F0.p && F.info == 0 && _high(() -> norm(_loops(ex.(Matrix(F.L)), ex.(Matrix(F.U))) - ex.(A)[F.p, :]) / norm(ex.(A))) < 400u
    end
    for m in (12, 90)
        A = _rn(T, 90, 90, 11); for i in 1:90; A[i, i] += 90; end
        B = _rn(T, 90, m, 12); K = copy(A)
        for M in (LowerTriangular(A), UpperTriangular(A), UnitLowerTriangular(A ./ 90), UnitUpperTriangular(A ./ 90))
            X = M \ B; Y = ldiv!(M, copy(B))
            @test X == Y && _high(() -> norm(_loops(ex.(Matrix(M)), ex.(X)) - ex.(B)) / norm(ex.(B))) < 100u && A == K
        end
        @test trsm_lower_ozaki!(copy(B), A) == LowerTriangular(A) \ B && _high(() -> norm(_loops(ex.(A), ex.(A \ B)) - ex.(B)) / norm(ex.(B))) < 1000u
        A[40, 40] = zero(T); @test_throws SingularException LowerTriangular(A) \ B
        @test_throws DimensionMismatch ldiv!(similar(B, 90, m + 1), UpperTriangular(A), B)
    end
    for (m, n) in ((100, 100), (130, 70), (60, 90)), p in (NoPivot(), ColumnNorm())
        A = _rn(T, m, n, 13); b = _rn(T, m, 2, 14); F = qr(A, p); Q = Matrix(F.Q); P = p isa NoPivot ? A : A[:, F.p]; G = _high(() -> qr(ex.(A), p) \ ex.(b))
        @test eltype(F.factors) == T && _high(() -> norm(_loops(ex.(Q), ex.(F.R)) - ex.(P)) / norm(ex.(A))) < 400u
        @test _high(() -> norm(_loops(permutedims(ex.(Q)), ex.(Q)) - I)) < 400u && norm(F.Q' * (F.Q * b) - b) < 400u * norm(b)
        @test _high(() -> norm(ex.(F \ b) - G) / norm(G)) < 1e5u
    end
    for n in (5, 8, 61, 150), s in (T(1), T(2)^(Int64(1) << 33))                                     # symmetric products, solves, H − σS
        A = _rn(T, n, n, 15); A = (A + A') * s; S = _rn(T, n, n, 16); x = _rn(T, n, 1, 17)[:]; σ = T(1) / 7
        L = tril(_rn(T, n, n, 18)) + T(4n) * I; y = similar(x); a, l, v = _high(() -> (_ex.(A / s), _ex.(L), _ex.(x)))
        @test _high(() -> norm(_ex.(HWP.symv!(y, A, x) / s) - vec(_loops(a, reshape(v, :, 1)))) / norm(a) / norm(v)) < 50u
        z = HWP.llt_solve!(copy(x), L); w = HWP.lt_solve!(copy(x), L)
        @test _high(() -> norm(vec(_loops(l, _loops(permutedims(l), reshape(_ex.(z), :, 1)))) - v) / norm(v)) < 1e3u
        @test _high(() -> norm(vec(_loops(permutedims(l), reshape(_ex.(w), :, 1))) - v) / norm(v)) < 1e3u
        B = HWP.shifted_lower!(fill(T(9), n, n), A, S, σ)
        @test all(B[i, j] == (i >= j ? A[i, j] - σ * S[i, j] : T(9)) for i in 1:n, j in 1:n)
    end
    let A = _rn(T, 40, 40, 19), x = _rn(T, 40, 1, 20)[:]
        A = A + A'; A[3, 5] = A[5, 3] = T(Inf); y = HWP.symv!(similar(x), A, x)
        @test all(i -> isfinite(y[i]) == !(i in (3, 5)), 1:40)
    end
    Z = _rn(T, 110, 110, 6); Z[:, 7] .= zero(T); @test lu(Z; check=false).info == 7 && lu(copy(Z); check=false).p == old(() -> lu(Z; check=false)).p
    for x in (T(Inf), T(-Inf), T(NaN))
        A = _rn(T, 40, 40, 7); A[3, 5] = x; P = A * _rn(T, 40, 40, 8)
        @test all(!isfinite, P[3, :]) && all(isfinite, P[[1:2; 4:40], :])
    end
    for k in (22, 25, 33, 41)                                                                      # beyond the exponents of the fast paths
        s = T(2)^(Int64(1) << k); A = _rn(T, 100, 100, 9); B = A * s; F = lu(B)
        @test norm((B * A) / s - A * A) < 100u * norm(A * A) && F.p == lu(A).p && norm((F.L * F.U - B[F.p, :]) / s) < 400u * norm(A)
        G = qr(B, ColumnNorm()); @test norm((Matrix(G.Q) * G.R - B[:, G.p]) / s) < 400u * norm(A) && norm(G \ B[:, 1:2] - Matrix{T}(I, 100, 2)) < 1e6u
        P = A' * A; C = cholesky(Symmetric(P * s)); C2 = cholesky(Symmetric(P * s, :L)); Q = qr(B)
        @test norm(C.L * C.L' / s - P) < 400u * norm(P) && norm(C2.L * C2.L' / s - P) < 400u * norm(P) && norm((Matrix(Q.Q) * Q.R - B) / s) < 400u * norm(A)
    end
    b = BigFloat(; precision=precision(T))
    for x in (0.0, -0.0, Inf, -Inf, NaN); @test isequal(HWP._get(T, HWP._put!(b, T(x))), T(x)) && isequal(b, big(x)); end
end

# 2026-12-25: a largest element just below a power of 2, with every digit full, is rounded up to one half of its scale; its sign was lost
@testset "wide: numbers with full digits, $T" for T in (HWP.WideFloat{3}, Wide256, Wide512, HWP.WideFloat{21})
    o = prevfloat(one(T)); D = length(o.c.d); u = big(2.0)^-precision(T)
    for x in (o, -o), j in 0:3, H in (D, D + 1)
        y = x; for _ in 1:j; y = x > 0 ? prevfloat(y) : nextfloat(y); end
        d = HWP._balance(HWP._to_fixed(HWP.WideVec(y).c, HWP._WI(1), Val(H)))
        @test _high(() -> abs(2 * sum(big(d[k][1]) * big(2.0)^(52 * (k - 1 - H)) for k in 1:H) - BigFloat(y; precision=2400)) <= big(2.0)^(-52H))
    end
    A = o .* [isodd(i * j + i ÷ 3) ? 1 : -1 for i in 1:24, j in 1:30]; B = _rn(T, 30, 24, 4) ./ 8; for i in 1:24; B[i, i] = isodd(i) ? o : -o; end
    old = set_matmul!(:ozaki)
    try
        for (X, Y) in ((A, B), (B, A), (A, copy(A')), (T(2)^-70 .* A, T(2)^90 .* B))
            _high(() -> (R = _loops(_ex.(X), _ex.(Y)); @test maximum(abs.(_ex.(X * Y) - R)) <= 200 * u * maximum(abs.(R))))
        end
        _high(() -> (R = _loops(_ex.(A), _ex.(A)'); @test maximum(abs.(_ex.(A * A') - R)) <= 200 * u * maximum(abs.(R))))
    finally
        set_matmul!(old)
    end
end
