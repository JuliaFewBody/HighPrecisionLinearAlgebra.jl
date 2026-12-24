# WidePacked: symmetric WideFloat matrices in packed storage, against dense ones
using WideFloats, Serialization
@testset "packed storage of $T" for T in (Wide256, Wide512)
    H = HighPrecisionLinearAlgebra; D = length(one(T).c.d); u = eps(T)
    full(s, k...) = (r = MersenneTwister(s); sum(T.(randn(r, k...)) .* T(2)^(-53i) for i in 0:cld(precision(T), 53)))
    sym(s, n) = (B0 = full(s, n, n); B0 + B0')
    @test WidePacked{D}(3) == zeros(T, 3, 3) && sizeof(WidePacked{D}(100).P.buf) < 0.4 * 100^2 * sizeof(T)
    @test_throws ArgumentError WidePacked{D}(SymPacked(3; precision=100))
    @testset "n = $n" for n in (1, 5, 8, 70, 300)
        A = sym(1, n); S = sym(2, n); for i in 1:n; S[i, i] += 30n; end
        P, Q = WidePacked(A), WidePacked(S); x = full(3, n); y = similar(x)
        @test all(abs.(P .- A) .<= 2u .* abs.(A)) && Matrix(P) == P == copy(P) && WidePacked(Matrix(P)) == P && eltype(P) == T
        @test norm(symv!(y, P, x) - A * x) < 20u * norm(A) * norm(x)
        σ = T(1) / 3; B = shifted_lower(P, Q, σ)
        @test all(abs(B[i, j] - (A[i, j] - σ * S[i, j])) <= 4u * (abs(A[i, j]) + abs(S[i, j])) for j in 1:n for i in j:n)
        V = full(4, n, 2); C = copy(P); add_lowrank_lower!(C, V, T(2) / 7); @test norm(Matrix(C) - (A + V * V' * (T(2) / 7))) < 20u * (norm(A) + norm(V)^2)
        for chol! in (chol_lower!, chol_lower_persist!, chol_lower_ozaki!, chol_lower_crt_left!)
            L = copy(Q); @test chol!(L) === true
            Ld = tril!(Matrix(L)); @test norm(Ld * Ld' - S) < 100u * norm(S)
            @test norm(S * llt_solve!(copy(x), L) - x) < 1e4u * norm(x) && norm(Ld' * lt_solve!(copy(x), L) - x) < 1e4u * norm(x)
        end
        N = copy(Q); N[n, n] = -N[n, n]; @test chol_lower_crt_left!(N) === false
        Y = full(5, n, 3); L = copy(Q); chol_lower!(L); @test norm(tril!(Matrix(L)) * trsm_lower_ozaki!(copy(Y), L) - Y) < 1e4u * norm(Y)
        P2, Q2 = copy(P), copy(Q); d = diagonal_scale!(P2, Q2)
        @test d isa Vector{T} && norm(Matrix(Q2) - d .* S .* d') < 20u * n && norm(Matrix(P2) - d .* A .* d') < 20u * norm(A)
    end
    n = 120; A = sym(6, n); S = sym(7, n); for i in 1:n; S[i, i] += 30n; end
    P, Q = WidePacked(A), WidePacked(S); λ = eigvals(Symmetric(Float64.(A)), Symmetric(Float64.(S)))[1]; σ = T(λ - 1e-3 * abs(λ))
    a = lowest_eig_si(A, S, σ); b = lowest_eig_si(P, Q, σ)
    @test abs(a[1] - b[1]) < 1e4u * abs(a[1]) && min(norm(a[2] - b[2]), norm(a[2] + b[2])) < sqrt(u) * norm(a[2])
    # continued factorization, disk, serialization, special values
    m = 90; L0 = copy(Q); chol_lower_ozaki!(L0); Lm = WidePacked(S[1:m, 1:m]); chol_lower_ozaki!(Lm); L1 = copy(Q); copy_leading!(L1, Lm)
    @test chol_lower_ozaki!(L1; done=m) && norm(Matrix(L1) - Matrix(L0)) < 100u * norm(S)
    mktempdir() do dir
        R = spill!(copy(P), dir); x = full(8, n); @test spilled(R) && !spilled(P) && R == P && symv!(similar(x), R, x) == symv!(similar(x), P, x)
        R = WidePacked{D}(n; dir=dir); copyto!(R, Q); @test chol_lower_ozaki_ooc!(R; budget=1e6) && norm(Matrix(R) - Matrix(L0)) < 100u * norm(S)
    end
    io = IOBuffer(); serialize(io, P); seekstart(io); @test deserialize(io) == P
    R = WidePacked{D}(4); for (k, v) in enumerate((T(Inf), T(-Inf), T(2)^(Int64(1) << 35), -zero(T))); R[4, k] = v; @test isequal(R[k, 4], v); end
end
