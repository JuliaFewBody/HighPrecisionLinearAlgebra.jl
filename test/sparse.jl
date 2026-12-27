# Elimination of sparse matrices with fixed nonzero positions, and sparse linear systems (src/sparse).
using SparseArrays
using WideFloats
using MultiFloats: MultiFloat

"x[1] y[1] + ... + x[n] y[n], minus all products but the last, in one accumulator"
function rounded_sum(b, x, y)
    a = HP._acc_zero(b); for k in eachindex(x); a = HP._acc_mul(b, a, x[k], y[k]); end
    for k in 1:length(x)-1; a = HP._acc_mul(b, a, HP._value_neg(b, x[k]), y[k]); end
    HP._acc_round(b, a)
end

@testset "sparse elimination" begin
    relerr(x, y) = setprecision(() -> Float64(maximum(abs, big.(x) .- y) / maximum(abs, y)), BigFloat, 2400)
    types = (Float64x2, Float64x3, Float64x4, WideFloat{3}, WideFloat{4}, Wide256, Wide512, Wide1024, Complex{Float64x2}, Complex{Float64x4}, Complex{Wide256})
    bits(::Type{MultiFloat{Float64,N}}) where {N} = 53N - 3; bits(::Type{WideFloat{D}}) where {D} = 52(D - 1); bits(::Type{Complex{T}}) where {T} = bits(T)
    # rows [A B; C D] with integer entries, A diagonally dominant; the pivots are the diagonal of A
    function example(n, m, k; density=0.1, r=1000)
        A = sprand(Bool, n, n, density) .* rand(-r:r, n, n) + sparse(1:n, 1:n, rand(20r:30r, n)); dropzeros!(A)
        [A sprand(Bool, n, m, density) .* rand(-r:r, n, m); sprand(Bool, k, n, density) .* rand(-r:r, k, n) sprand(Bool, k, m, density) .* rand(-r:r, k, m)]
    end
    schur(M, n) = (E = Rational{BigInt}.(Matrix(M)); E[n+1:end, n+1:end] - E[n+1:end, 1:n] * (E[1:n, 1:n] \ E[1:n, n+1:end]))
    dense(S, R, n, k, m) = (X = zeros(eltype(R), k, m); for (x, i, j) in zip(R, result_positions(S)...); X[i-n, j-n] = x; end; X)

    @testset "Schur complement against exact numbers" begin
        n, m, k = 40, 7, 5; M = example(n, m, k); S = SparseElimination(M, [1:n; zeros(Int, k)]); ref = schur(M, n)
        for T in types, np in (1, 11)
            f = T.(1 .+ (0:np-1)); R = eliminate(S, T.(nonzeros(M)) .* transpose(f))      # a common factor of all entries stays a factor
            @test eltype(R) == T && all(j -> relerr(dense(S, R[:, j], n, k, m), ref .* j) < 2.0^(8 - bits(T)), 1:np)
        end
        # a few complex entries: factors that are 1, real or complex, and points in which only some of the eight numbers are real
        Z = Complex{Rational{BigInt}}.(M); c = rand(1:length(nonzeros(M)), 6); nonzeros(Z)[c] .+= im .* rand(1:99, 6); D = Z[1:n, 1:n]
        nonzeros(Z) .//= [i <= n && isodd(i) ? -D[i, i] : 1 for i in rowvals(Z)]; exact(E) = E[n+1:end, n+1:end] - E[n+1:end, 1:n] * (Matrix(E[1:n, 1:n]) \ Matrix(E[1:n, n+1:end])); cref = exact(Z); rref = exact(real(Z))
        for T in filter(T -> T <: Complex, types), t in (1:9, 1:3)
            X = [T(big(j in t ? z : complex(real(z)))) for z in nonzeros(Z), j in 1:9]; R, loss = eliminate(S, X; loss=true)
            @test eliminate(S, X) == R && all(j -> relerr(dense(S, R[:, j], n, k, m), j in t ? cref : rref) < 2.0^(9 - bits(T)), 1:9) && all(<(20), loss)
        end
        x = eliminate(S, BigFloat.(nonzeros(M))); @test x isa Vector{BigFloat} && relerr(dense(S, x, n, k, m), ref) < 1e-70
        @test relerr(dense(S, eliminate(S, nonzeros(M)), n, k, m), ref) < 1e-12              # integers: Float64
        for p0 in (elimination_primes(9), fill(UInt64(1000003), 9), UInt64[1009, 10007, 100003, 65537, 7919, 1299709, 15485863, 104729, 611953])
            R, ok = eliminate_mod(S, repeat(nonzeros(M), 1, 9), p0)
            @test all(j -> !ok[j] || dense(S, R[:, j], n, k, m) == [mod(numerator(x) * invmod(denominator(x), big(p0[j])), p0[j]) for x in ref], 1:9)
            @test all(ok) || p0[1] == 1009
        end
        @test eliminate_mod(S, repeat(nonzeros(M), 1, 0), Int[]) == (zeros(UInt64, S.nres, 0), Bool[]) && size(eliminate(S, zeros(Wide256, S.npar, 0))) == (S.nres, 0)
    end

    @testset "parameters, repeated entries and cancellation" begin
        # rows: x1 + p1 x2 - p1 x3;  x2 - x3 + p2 x4;  result x1 + x4.  Column 3 cancels in the result: x1 + x4 -> p1 p2 x4 + x4
        ptr = [1, 4, 8, 10]; cols = [1, 2, 3, 2, 3, 4, 4, 1, 4]; piv = [1, 2, 0]
        par = [1, 2, 2, 1, 1, 3, 3, 1, 1]; coef = [1, 1, -1, 1, -1, 3, -2, 1, 1]
        S = SparseElimination(4, ptr, cols, piv; par, coef)
        @test result_positions(S) == ([3], [4])
        for T in types; @test eliminate(S, T[1, 3, 5]) == T[16]; end
        q = elimination_primes(2); @test eliminate_mod(S, [1 1; 3 -3; 5 5], q) == (UInt64[16 q[2]-14], [true, true])
        # the same, with the steps given; and with a relation between the parameters
        @test eliminate(SparseElimination(4, ptr, cols, piv, [1, 1, 1, 3], [1, 2], [1, 3, 5, 6], [2, 3, 3, 4, 4]; par, coef), Wide256[1, 3, 5]) == [16]
        @test SparseElimination(2, [1, 2, 4], [1, 1, 2], [1, 0]; par=[1, 2, 3], sample=[1, 0, 1]).ops == 0
        ptr2 = [1, 3, 5]; c2 = [1, 2, 1, 2]
        @test SparseElimination(2, ptr2, c2, [1, 0]).nres == 1 && SparseElimination(2, ptr2, c2, [1, 0]; sample=[2, 3, 4, 6]).nres == 0
        z = SparseElimination(2, ptr2, c2, [1, 0]); q = elimination_primes(3)
        @test eliminate_mod(z, [Int(q[1]) 5 1; 1 1 1; 1 1 1; 1 1 1], q)[2] == [false, true, true]         # a pivot that is zero modulo a prime
        @test !isfinite(eliminate(z, Wide256[0, 1, 1, 1])[1]) && !isfinite(eliminate(z, Float64x2[0, 1, 1, 1])[1])
    end

    @testset "lost digits" begin
        # rows [a b c; d e f; g h 0]: the second pivot is e - d b / a
        S = SparseElimination(3, [1, 4, 7, 9], [1, 2, 3, 1, 2, 3, 1, 2], [1, 2, 0]); p(e) = [3, 5, 1, 6, e, 7, 2, 4]
        for T in types
            P = [T.(p(big(10) + big(2.0)^-n))[i] for i in 1:8, n in (2, 20, 33, 50, 5, 10, 40, 44, 90)]; R, loss = eliminate(S, P; loss=true)
            @test R == eliminate(S, P) && loss isa Vector{Float64} && all(abs.(loss .- log2(10) .- (2, 20, 33, 50, 5, 10, 40, 44, 90)) .<= 3)
            @test eliminate(S, P[:, 2]; loss=true) == (R[:, 2], loss[2])
            @test eliminate(S, T.(p(0)); loss=true)[2] <= 2 && eliminate(S, T.(p(10)); loss=true)[2] >= bits(T) - 5      # no cancellation; all digits
        end
        @test eliminate(S, Wide256.(p(NaN)); loss=true)[2] == Inf && eliminate(S, Float64x4.(p(NaN)); loss=true)[2] == Inf
        n = 90; M = example(n, 12, 9; r=3); S = SparseElimination(M, [1:n; zeros(Int, 9)]); P = float.(nonzeros(M)) .* (1 .+ rand(length(nonzeros(M)), 9) ./ 64); old = HP._SPARSE_TEAM[]
        r, l = eliminate(S, big.(P); loss=true); l2 = similar(l); R = similar(Wide256.(r))
        try
            for team in (1, 4), T in (Wide256, Float64x4, Complex{Wide256})
                HP._SPARSE_TEAM[] = team; @test all(abs.(eliminate(S, T.(P); loss=true)[2] .- l) .<= 3)
            end
        finally; HP._SPARSE_TEAM[] = old; end
        @test eliminate!(R, S, Wide256.(P); loss=l2) === R && all(abs.(l2 .- l) .<= 3)
        @test_throws DimensionMismatch eliminate!(R, S, Wide256.(P); loss=zeros(3))
        x, y = eliminate(S, P; loss=true); @test x ≈ r && all(abs.(y .- l) .<= 3)                   # Float64
    end

    @testset "threads that share one elimination" begin
        n, m, k = 90, 12, 9; M = example(n, m, k); S = SparseElimination(M, [1:n; zeros(Int, k)]); old = HP._SPARSE_TEAM[]
        q = elimination_primes(20); N = repeat(nonzeros(M), 1, 20); small = [Int(q[1]) 5 1; 1 1 1; 1 1 1; 1 1 1]; z = SparseElimination(2, [1, 3, 5], [1, 2, 1, 2], [1, 0])
        L = SparseSolver(M[1:n, 1:n]); B = Wide256.(rand(-9:9, n, 20))
        try
            for T in types
                V = T.(nonzeros(M)) .* transpose(T.(1:20)); HP._SPARSE_TEAM[] = 1; R = eliminate(S, V)
                for team in (2, 3, 8, 0), np in (1, 8, 20); HP._SPARSE_TEAM[] = team; @test eliminate(S, V[:, 1:np]) == R[:, 1:np]; end
            end
            HP._SPARSE_TEAM[] = 1; R = eliminate_mod(S, N, q); X = sparse_solve(L, Wide256.(repeat(nonzeros(M[1:n, 1:n]), 1, 20)), B)
            for team in (2, 4)
                HP._SPARSE_TEAM[] = team; @test eliminate_mod(S, N, q) == R && eliminate_mod(z, small, q[1:3])[2] == [false, true, true]
                @test sparse_solve(L, Wide256.(repeat(nonzeros(M[1:n, 1:n]), 1, 20)), B) == X
            end
        finally
            HP._SPARSE_TEAM[] = old
        end
        b = HP._LazyWide{5,false}(); @test HP._team_size(b, S, 10^6) == 1                      # small matrices: one thread each
    end

    @testset "long rows and very different sizes" begin
        # result row over n independent pivot rows: sum of n products in one accumulator
        n = 5000; ptr = [collect(1:2:2n+1); 3n + 1]; cols = [c for i in 1:n for c in (i, n + 1)]; append!(cols, 1:n); piv = [1:n; 0]
        S = SparseElimination(n + 1, ptr, cols, piv); @test S.maxuse == n
        a = rand(1:2^40, n); b = rand(-2^40:2^40, n); c = rand(1:2^40, n); P = [vec(permutedims([a b])); c]
        ref = -sum(big.(c) .* b .// a); big1 = [vec(permutedims([ones(Int, n) fill(-(2^50 - 1), n)])); fill(2^50 - 1, n)]
        for T in types
            @test relerr(eliminate(S, T.(P)), [BigFloat(ref; precision=2400)]) < 2.0^(16 - bits(T))
            T <: Union{WideFloat,Complex{<:WideFloat}} && @test eliminate(S, T.(big1)) == [n * T(2^50 - 1)^2]
            e = T.(2.0 .^ rand(-400:400, n)); d = T.(2.0 .^ rand(-300:300, n)); X = copy(T.(P)); X[1:2:2n] .*= e; X[2:2:2n] .*= e .* d; X[2n+1:3n] ./= d
            @test relerr(eliminate(S, X), [BigFloat(ref; precision=2400)]) < 2.0^(16 - bits(T))
        end
        p = elimination_primes(8); R, ok = eliminate_mod(S, repeat([-1; 1; big1[3:end]], 1, 8), p)
        @test all(ok) && all(j -> R[j] == mod((n - 1) * big(2^50 - 1)^2 + 2^50 - 1, p[j]), 1:8)
    end

    @testset "rounding of the accumulators" begin
        # sums in which almost everything cancels, one after the other in the same accumulator
        for T in types
            T <: Complex && continue
            b = HP._lazy_arith(T); worst = 0.0; g = setprecision(BigFloat, 3000) do
                for _ in 1:200
                    x = [T(ldexp(BigFloat(rand(-big(2)^900:big(2)^900)), -900 + rand(-60:60))) for _ in 1:8, _ in 1:6]; y = [T(ldexp(BigFloat(rand(-big(2)^900:big(2)^900)), -900)) for _ in 1:8, _ in 1:6]
                    v(z, k) = HP._from_lanes(b, ntuple(l -> z[l, k], Val(8)))
                    r = HP._late(rounded_sum, b, [v(x, k) for k in 1:6], [v(y, k) for k in 1:6])
                    for l in 1:8
                        t = sum(big(x[l, k]) * big(y[l, k]) for k in 1:6) - sum(big(x[l, k]) * big(y[l, k]) for k in 1:5)
                        worst = max(worst, Float64(abs(big(HP._to_lane(b, r, l)) - t) / maximum(abs(big(x[l, k]) * big(y[l, k])) for k in 1:6)))
                    end
                end
                worst
            end
            @test g < 2.0^(6 - bits(T))
        end
    end

    @testset "sparse linear systems" begin
        for n in (30, 120), T in (Float64x2, Float64x4, Wide256, Complex{Float64x2}, Complex{Wide256})
            A0 = sprand(n, n, 4 / n) + sparse(1.0I, n, n); A = SparseMatrixCSC(n, n, A0.colptr, A0.rowval, T <: Complex ? T.(complex.(A0.nzval, rand(nnz(A0)))) : T.(A0.nzval))
            res(A, x, b) = relerr(b .+ (big.(Matrix(A)) * big.(x) .- big.(b)) .* 1, big.(b))
            b = T.(rand(n)); B = T.(rand(n, 2)); κ = cond(ComplexF64.(Matrix(A)))
            @test res(A, sparse_solve(A, b), b) < κ * 2.0^(12 - bits(T)) && res(A, sparse_solve(A, B), B) < κ * 2.0^(12 - bits(T))
            F = SparseSolver(A); G = SparseSolver(A; nrhs=2); np = 9; V = nonzeros(A) .* T.(1 .+ rand(nnz(A), np) ./ 64); C = T.(rand(n, 2, np))
            X = sparse_solve(F, V, C[:, 1, :]); Y = sparse_solve(G, V, C); An(j) = SparseMatrixCSC(n, n, A.colptr, A.rowval, V[:, j])
            @test all(j -> res(An(j), X[:, j], C[:, 1, j]) < κ * 2.0^(16 - bits(T)) && res(An(j), Y[:, :, j], C[:, :, j]) < κ * 2.0^(16 - bits(T)), 1:np)
            @test sparse_solve(F, V[:, 1], C[:, 1, 1]) == X[:, 1]
        end
        H = [Wide256(1) / (i + j - 1) for i in 1:14, j in 1:14]; b = Wide256.(1:14); x = sparse_solve(sparse(H), b)       # too ill-conditioned for Float64
        @test relerr(H * x, big.(b)) < 1e-50
        @test_throws SingularException sparse_solve(sparse(Wide256[1 1; 1 1]), Wide256[1, 2])
        @test_throws DimensionMismatch sparse_solve(sparse(H), Wide256.(1:3))
    end

    @testset "wrong arguments" begin
        good = (2, [1, 3, 5], [1, 2, 1, 2], [1, 0]); S = SparseElimination(good...)
        @test_throws ArgumentError SparseElimination(1, good[2:end]...)
        @test_throws ArgumentError SparseElimination(2, [1, 3, 6], good[3:end]...)
        @test_throws ArgumentError SparseElimination(good[1:3]..., [3, 0])
        @test_throws ArgumentError SparseElimination(good[1:3]..., [0, 1])
        @test_throws ArgumentError SparseElimination(2, [1, 2, 4], [2, 1, 2], [1, 0])                         # empty pivot
        @test_throws ArgumentError SparseElimination(good...; coef=[1, 1, 1, 0.5])
        @test_throws DimensionMismatch SparseElimination(good...; par=1:3)
        @test_throws ArgumentError SparseElimination(good..., [1, 1, 2], [2], [1, 2, 3], [2, 2])               # a row that uses itself
        @test_throws ArgumentError SparseElimination(good..., [1, 1, 2], [1], [1, 2, 4], [2, 2, 2])            # a column twice
        @test_throws DimensionMismatch eliminate(S, Wide256[1, 2, 3])
        @test_throws ArgumentError eliminate_mod(S, reshape(1:4, :, 1), [2])
        @test_throws ArgumentError eliminate_mod(S, reshape(1:4, :, 1), [UInt64(2)^51 + 1])
        @test_throws DimensionMismatch eliminate_mod(S, reshape(1:4, :, 1), [3, 5])
    end
end
