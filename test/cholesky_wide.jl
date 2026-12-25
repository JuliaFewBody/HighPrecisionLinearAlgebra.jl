# Cholesky with the panels on the digits of WideFloats.jl (src/wide, src/factor/cholesky_left_wide.jl)
using WideFloats
const HW = HighPrecisionLinearAlgebra
_exact(x::MultiFloat) = sum(BigFloat, x._limbs)
_exact(x) = BigFloat(x)

@testset "wide: copies, $T" for T in (Float64x3, Float64x4, WideFloat{5}, Wide256, WideFloat{11})
    rng = MersenneTwister(1); bits = HW._nbits(zeros(T, 1, 1))
    setprecision(BigFloat, 700) do
        for D in (6, 11)
            X = WideFloat{D}; A = zeros(T, 1, 1); ok = true
            for _ in 1:2000
                b = rand(rng, (1, -1)) * big(2.0)^rand(rng, -300:300) * (1 + rand(rng, BigFloat) * big(2.0)^-rand(rng, (0, 60, 120)))
                A[1, 1] = X(b); T <: MultiFloat && HW._wide_set!(A, 1, 1, X(b))
                ok &= abs(_exact(A[1, 1]) - b) <= abs(b) * (big(2.0)^(1 - bits) + big(2.0)^(-52(D - 1)))
                ok &= abs(BigFloat(HW._wide_get(X, A, 1, 1)) - _exact(A[1, 1])) <= abs(b) * big(2.0)^(-52(D - 1))
                T <: MultiFloat && (y = A[1, 1]._limbs; ok &= all(y[k] + y[k+1] == y[k] for k in 1:length(y)-1))
            end
            @test ok
            HW._wide_set!(A, 1, 1, zero(X)); @test iszero(A[1, 1]) && iszero(HW._wide_get(X, A, 1, 1))
        end
    end
end

@testset "wide: reconstruction and residues, $D digits" for D in HW._WIDE_SIZES
    rng = MersenneTwister(D); bits = 52(D - 1) + 1; cp = HW._crt_params(bits, 200); w = HW._WideCrt{D}(cp); nm = length(cp.p); ps = Int.(cp.p)
    sym(r, p) = r > p ÷ 2 ? r - p : r
    pz = zeros(8, nm + 2); wrong = 0; wrongres = 0; B = w.B
    setprecision(BigFloat, 4 * 52 * 22) do
        for t in 1:200
            # integers of all sizes, also close to 0, where the multiple of P to subtract is largest
            zs = [rand(rng, -1:2:1) * rand(rng, big(0):big(2)^rand(rng, 1:2B-2)) for _ in 1:8]
            Z = [Float64(sym(Int(mod(z, p)), p)) for z in zs, p in ps]
            y = GC.@preserve Z pz HW._balance(HW._sub_reconstructed(ntuple(_ -> HW._WI(0), Val(D + 1)), pointer(Z), 64, w, pointer(pz)))
            for l in 1:8
                b = -sum(big(y[k][l]) * big(2.0)^(52 * (k - 1 - D)) for k in 1:D)
                wrong += abs(b - big(zs[l]) * big(2.0)^(-2B)) > big(2.0)^(2 - 52D)
            end
            x = [rand(rng, -1:2:1) * big(2.0)^(-rand(rng, 1:B)) * rand(rng, BigFloat) / 2 for _ in 1:8]
            f = [HW._fixed_digits(WideFloat{D}(v), 0, Val(D)) for v in x]; R = zeros(8, nm)
            GC.@preserve R HW._fixed_residues!(pointer(R), ntuple(k -> HW._WF(ntuple(l -> f[l][k], 8)), Val(D)), w)
            for l in 1:8
                v = sum(big(f[l][k]) * big(2.0)^(52 * (k - 1 - D)) for k in 1:D) * big(2.0)^B; r = floor(BigInt, v)
                wrongres += !(all(mod(Int(R[l, m]) - r, ps[m]) == 0 for m in 1:nm) || all(mod(Int(R[l, m]) - r - 1, ps[m]) == 0 for m in 1:nm))
            end
        end
    end
    @test wrong == 0
    @test wrongres == 0
end

_wide_chol!(A::AbstractMatrix{<:WideFloat}) = HW._wide_direct!(A; ifma=false, sme=false) == 0
_wide_chol!(A) = chol_lower_crt_left!(A; ifma=false, sme=false)
_wide_chol_nan(N) = eltype(N) <: WideFloat ? chol_lower_crt_left!(N) : _wide_chol!(N)

@testset "wide: Cholesky, $T" for (T, bits) in ((Float64x3, 0), (Float64x4, 0), (WideFloat{5}, 0), (Wide256, 0), (WideFloat{9}, 0), (BigFloat, 212), (BigFloat, 256),
                                               (BigFloat, 320), (BigFloat, 512), (BigFloat, 1024))
    setprecision(BigFloat, bits == 0 ? 256 : bits) do
        for M in (bits > 512 ? (100,) : (97, 200))
            G = randn(MersenneTwister(M), M, M); S = T.(G * G' / M + I); u = big(2.0)^-HW._nbits(S)
            @test HW._wide_chol(S, HW._nbits(S), M, 0)
            L = deepcopy(S); T === BigFloat || (L[1, M] = T(77))
            @test _wide_chol!(L)
            @test T === BigFloat || L[1, M] == T(77)                                     # the other triangle is not touched
            setprecision(BigFloat, 1200) do
                Lb = tril(_exact.(L)); @test maximum(abs.(tril(Lb * Lb' - _exact.(S)))) < 20u
            end
            k = M ÷ 2 + 7; N = deepcopy(S); N[k, k] = T(1e-3); C = deepcopy(N)                # fails at column k
            if T <: WideFloat
                @test HW._wide_direct!(C; ifma=false, sme=false) == k && !(C[k, k] > 0)       # the pivot, as `_chol_info` expects
                @test HW._chol_info(C) == k && triu(C, 1) == triu(N, 1)
            else
                @test !_wide_chol!(C) && HW._chol_info(C) == k
            end
            N[M, 1] = T(NaN); @test !_wide_chol_nan(N)
        end
    end
end

@testset "wide: difficult matrices" begin
    old(f) = (HW._WIDE[] = false; try; f(); finally; HW._WIDE[] = true; end)
    setprecision(BigFloat, 512) do
        M = 140; a = [big(1.03)^i for i in 0:M-1]; S = [2sqrt(a[i] * a[j]) / (a[i] + a[j]) for i in 1:M, j in 1:M]      # nearly singular
        x = BigFloat.(randn(MersenneTwister(2), M)); b = S * x; A = deepcopy(S); B = deepcopy(S)
        @test _wide_chol!(A) && old(() -> _wide_chol!(B))
        e(L) = Float64(norm(llt_solve!(deepcopy(b), L) - x) / norm(x))
        @test Float64(minimum(diag(A))) < 1e-25 && e(A) < 10e(B)
        A = Matrix{BigFloat}(4I, 200, 200); @test _wide_chol!(A) && all(A[i, j] == (i == j ? 2 : 0) for j in 1:200 for i in j:200)
        rng = MersenneTwister(5); s = [big(10.0)^rand(rng, -200:200) for _ in 1:130]; X = randn(rng, 130, 130); P = X * X' / 130 + I
        A = [P[i, j] * s[i] * s[j] for i in 1:130, j in 1:130]; B = deepcopy(A)                                          # rows of very different size
        @test _wide_chol!(A) && old(() -> _wide_chol!(B)) && maximum(abs(A[i, j] - B[i, j]) / s[i] for j in 1:130 for i in j:130) < 8eps(BigFloat)
        A = SymPacked(S); B = deepcopy(S); @test _wide_chol!(A) && _wide_chol!(B) && all(A[i, j] == B[i, j] for j in 1:M for i in j:M)
    end
end

@testset "wide: cholesky($T)" for T in (Float64x4, Wide256, WideFloat{12})
    for M in (90, 130), uplo in (:U, :L)
        G = randn(MersenneTwister(3), M, M); S = Symmetric(T.(G * G' / M + I), uplo); F = cholesky(S)
        @test F isa Cholesky{T} && F.uplo == first(string(uplo)) && norm(F.L * F.L' - S) < 100M * eps(T) * norm(S)
        N = Matrix(S); N[60, 60] = T(1e-3); @test cholesky(Symmetric(N, uplo); check=false).info == 60
        @test_throws PosDefException cholesky(Symmetric(N, uplo))
    end
end

@testset "wide: numbers next to powers of 2, $D digits" for D in HW._WIDE_SIZES
    rng = MersenneTwister(D); lane(x::HW._WCore8{E}, l) where {E} = big(WideFloat{E}(WideFloats.lane(x, l)))
    setprecision(BigFloat, 1200) do
        wrong = zeros(Int, 3)
        for t in 1:300
            v = [rand(rng, (-1, 1)) * (1 + rand(rng, (-1, -1, 0, 1)) * big(2.0)^-rand(rng, 1:52D-60)) * big(2.0)^rand(rng, (-52, -9, 0, 1, 52, 104)) for _ in 1:8]
            w = WideFloat{D}.(v); v = big.(w); x = WideFloats.join_lanes(ntuple(l -> w[l].c, 8)); e = HW._WI(ntuple(l -> exponent(v[l]) + 2 + (t % 3) * 4, 8))
            y = HW._from_fixed(HW._balance(HW._to_fixed(x, e, Val(D))), e, Val(D))
            wrong[1] += count(l -> abs(lane(y, l) - v[l]) > abs(v[l]) * big(2.0)^(12 - 52D), 1:8)
            for N in (3, 4)
                z = HW._to_limbs(x, Val(N)); s = [sum(big(z[n][l]) for n in 1:N) for l in 1:8]
                wrong[2] += count(l -> abs(s[l] - v[l]) > abs(v[l]) * big(2.0)^(-52N), 1:8)
                r = HW._from_limbs(z, WideFloat{D}); wrong[3] += count(l -> abs(lane(r, l) - s[l]) > abs(s[l]) * big(2.0)^(8 - 52 * min(D, 21)), 1:8)
            end
        end
        @test wrong == [0, 0, 0]
    end
end

@testset "wide: Cholesky of a unit diagonal with small entries, $T" for T in (Float64x3, Float64x4, Wide256, BigFloat)
    setprecision(BigFloat, 256) do
        for k in (20, 53, 60, 104, 120), M in (100, 200)
            G = randn(MersenneTwister(M), M, M); S = [i == j ? T(1.0) : T(G[i, j] + G[j, i]) * T(2.0)^-k for i in 1:M, j in 1:M]
            e(x) = x isa MultiFloat ? sum(BigFloat, x._limbs) : BigFloat(x)
            for f! in (_wide_chol!, chol_lower_crt_left!)                                       # dgemm products, and the default (IFMA where there is one)
                A = fresh(S); @test f!(A)
                L = tril(e.(A)); @test all(>(0), diag(L)) && maximum(abs, L * L' - e.(S)) < 100 * big(2.0)^-HW._nbits(S)
            end
        end
    end
end

# rows almost parallel, with elements of L just below 1: their top digit is 2^51
@testset "wide: Cholesky with elements next to powers of 2, $T" for T in (Float64x4, Wide256, WideFloat{9}, Wide512, BigFloat)
    setprecision(BigFloat, 256) do
        for M in (100, 200), c in (1, 4, 0.75)
            G = randn(MersenneTwister(M), M, M); u = c * (1 - big(2.0)^-70)
            S = [T(u * (1 + big(2.0)^-90 * sum(G[i, l] * G[j, l] for l in 1:M))) for i in 1:M, j in 1:M]
            for f! in (_wide_chol!, chol_lower_crt_left!)
                A = fresh(S); @test f!(A)
                setprecision(BigFloat, 1200) do
                    L = tril(_exact.(A)); @test maximum(abs.(tril(L * L' - _exact.(S)))) < 20c * big(2.0)^-HW._nbits(S)
                end
            end
        end
    end
end
