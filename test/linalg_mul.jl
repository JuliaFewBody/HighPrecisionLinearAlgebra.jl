@testset "LinearAlgebra integration: mul! and *" begin
    # reference: the products of the exact values, summed in BigFloat at 4·bits (plain loops, not mul!)
    function exact(A, B, bits)
        setprecision(BigFloat, 4bits) do
            Ab = BigFloat.(A); Bb = BigFloat.(B); M, K = size(Ab); N = size(Bb, 2)
            [sum(Ab[i, k] * Bb[k, j] for k in 1:K) for i in 1:M, j in 1:N]
        end
    end
    # error relative to the row and column maxima, in units of 2^-bits
    function relerr(C, R, A, B, bits)
        setprecision(BigFloat, 4bits) do
            ma = [maximum(abs, BigFloat.(A[i, :])) for i in axes(A, 1)]; mb = [maximum(abs, BigFloat.(B[:, j])) for j in axes(B, 2)]
            maximum(abs(BigFloat(C[i, j]) - R[i, j]) / (ma[i] * mb[j] * size(A, 2)) for i in axes(C, 1), j in axes(C, 2)) * BigFloat(2)^bits
        end
    end
    old = HP.set_matmul!(:auto)
    try
        for (T, bits) in ((Float64x2, 106), (Float64x4, 212), (BigFloat, 300))
            setprecision(BigFloat, T === BigFloat ? bits : 256) do
                for (M, K, N) in ((1, 1, 1), (3, 5, 4), (40, 70, 50), (64, 33, 64))
                    A = T.(randn(M, K)); B = T.(randn(K, N))
                    R = exact(A, B, bits)
                    @test HP.matmul_method(T, M, N, K) in (:ozaki, :naive)
                    C = A * B
                    @test C isa Matrix{T} && size(C) == (M, N)
                    @test relerr(C, R, A, B, bits) < 8
                    # transposes and views
                    At = Matrix(transpose(A)); Bt = Matrix(transpose(B))
                    @test relerr(transpose(At) * B, R, A, B, bits) < 8
                    @test relerr(A * Bt', R, A, B, bits) < 8
                    @test relerr(view(A, :, :) * view(B, :, :), R, A, B, bits) < 8
                    # 5-argument mul!: C ← α A B + β C
                    C0 = T.(randn(M, N))
                    for (α, β) in ((1, 0), (-1, 1), (2.5, -0.5), (0, 3))
                        C1 = T === BigFloat ? [BigFloat(x) for x in C0] : copy(C0)
                        mul!(C1, A, B, α, β)
                        R1 = setprecision(() -> [α * R[i, j] + β * BigFloat(C0[i, j]) for i in 1:M, j in 1:N], BigFloat, 4bits)
                        @test relerr(C1, R1, A, B, bits) < 8 + 4abs(β)
                    end
                    for mode in (:ozaki, :naive, :generic)
                        HP.set_matmul!(mode)
                        @test relerr(A * B, R, A, B, bits) < (mode === :ozaki ? 8 : 4K + 8)
                    end
                    HP.set_matmul!(:auto)
                end
            end
        end
        # BigFloat: new element objects at the current precision; references to old elements keep their values
        setprecision(BigFloat, 200) do
            A = BigFloat.(randn(40, 40)); B = BigFloat.(randn(40, 40)); C = BigFloat.(ones(40, 40))
            x = C[1, 1]; mul!(C, A, B)
            @test x == 1 && C[1, 1] !== x
            @test precision(C[2, 3]) == 200
            C2 = setprecision(() -> A * B, BigFloat, 120)
            @test precision(C2[1, 1]) == 120
            u = BigFloat(7); D = fill(u, 40, 40)       # one object in every element
            mul!(D, A, B, 1, 1)
            @test u == 7 && D[1, 1] !== D[1, 2]
        end
        # the time model: plain products for tiny matrices, Ozaki for large ones, and a crossover in between
        for T in (Float64x2, Float64x4, BigFloat)
            @test matmul_method(T, 8, 8, 8) === :naive && matmul_method(T, 1000, 1000, 1000) === :ozaki
            @test matmul_method(T, 0, 10, 10) === :naive
            @test matmul_time(T, 500, 500, 500, :ozaki) > 0 && matmul_time(T, 500, 500, 500, :naive) > 0
        end
        @test_throws ArgumentError matmul_time(Float64x2, 10, 10, 10, :fast)
        A = Float64x2.(randn(40, 40))
        @test_throws ArgumentError mul!(A, A, A)
        @test_throws DimensionMismatch mul!(zeros(Float64x2, 3, 3), Float64x2.(randn(3, 4)), Float64x2.(randn(3, 3)))
        @test_throws ArgumentError HP.set_matmul!(:fast)
        # no method ambiguities introduced in LinearAlgebra.mul!
        amb = filter(p -> any(m -> m.module === HighPrecisionLinearAlgebra, p), Test.detect_ambiguities(HighPrecisionLinearAlgebra, LinearAlgebra))
        isempty(amb) || foreach(println, amb)
        @test isempty(amb)
    finally
        HP.set_matmul!(old)
    end
end

@testset "LinearAlgebra integration: matrix × vector" begin
    # reference: Σ_k A[i,k] x[k] of the exact values at 4·bits; error relative to Σ_k |A[i,k]| |x[k]|, in units of 2^-bits
    exact(A, x, bits) = setprecision(() -> [sum(BigFloat(A[i, k]) * BigFloat(x[k]) for k in axes(A, 2); init=BigFloat(0)) for i in axes(A, 1)], BigFloat, 4bits)
    function relerr(y, r, A, x, bits)
        isempty(y) && return 0.0
        setprecision(BigFloat, 4bits) do
            Float64(maximum(abs(BigFloat(y[i]) - r[i]) / max(sum(abs(BigFloat(A[i, k]) * BigFloat(x[k])) for k in axes(A, 2); init=BigFloat(0)), floatmin(Float64))
                            for i in eachindex(y)) * BigFloat(2)^bits)
        end
    end
    old = HP.set_matmul!(:auto)
    try
        for (T, bits) in ((Float64x2, 106), (Float64x4, 212), (BigFloat, 300))
            setprecision(BigFloat, T === BigFloat ? bits : 256) do
                # sizes cover: one block, several row blocks, few rows with the K terms split, and empty dimensions
                for (M, K) in ((1, 1), (5, 3), (300, 40), (40, 3000), (600, 1100), (0, 5), (5, 0))
                    A = T.(randn(M, K)); x = T.(randn(K))
                    r = exact(A, x, bits); tol = 2K + 8
                    y = A * x
                    @test y isa Vector{T} && length(y) == M
                    @test relerr(y, r, A, x, bits) < tol
                    At = Matrix(transpose(A))
                    @test relerr(transpose(At) * x, r, A, x, bits) < tol
                    @test relerr(At' * x, r, A, x, bits) < tol
                    @test relerr((x' * At)', r, A, x, bits) < tol
                    # strided views of A, x and y
                    xx = T.(randn(2K)); xx[1:2:end] .= x
                    yy = T === BigFloat ? [BigFloat(0) for _ in 1:3M] : zeros(T, 3M)
                    mul!(view(yy, 1:3:3M), view(A, :, :), view(xx, 1:2:2K))
                    @test relerr(yy[1:3:end], r, A, x, bits) < tol
                    # y ← α A x + β y
                    y0 = T.(randn(M))
                    for (α, β) in ((1, 0), (-1, 1), (2.5, -0.5), (0, 3), (-1, 0))
                        y1 = T === BigFloat ? [BigFloat(v) for v in y0] : copy(y0)
                        mul!(y1, A, x, α, β)
                        r1 = setprecision(() -> [α * r[i] + β * BigFloat(y0[i]) for i in 1:M], BigFloat, 4bits)
                        @test relerr(y1, r1, A, x, bits) < abs(α) * tol + 4abs(β) + 4
                    end
                    # the same result as LinearAlgebra's generic method (to its own rounding error)
                    HP.set_matmul!(:generic)
                    yg = A * x
                    HP.set_matmul!(:auto)
                    @test relerr(yg, r, A, x, bits) < tol
                end
            end
        end
        # BigFloat: new element objects at the current precision
        setprecision(BigFloat, 200) do
            A = BigFloat.(randn(30, 20)); x = BigFloat.(randn(20)); u = BigFloat(7); y = fill(u, 30)
            mul!(y, A, x, 1, 1)
            @test u == 7 && y[1] !== y[2] && precision(y[3]) == 200
            y2 = setprecision(() -> A * x, BigFloat, 120)
            @test precision(y2[1]) == 120
        end
        # errors
        A = Float64x2.(randn(20, 20)); x = Float64x2.(randn(20))
        @test_throws ArgumentError mul!(x, A, x)
        @test_throws DimensionMismatch mul!(zeros(Float64x2, 3), Float64x2.(randn(3, 4)), Float64x2.(randn(3)))
        # the K-split is fixed by the sizes: the same bits as a serial evaluation of the same blocks
        B = Float64x2.(randn(40, 4000)); z = Float64x2.(randn(4000))
        nrb, nkb = HP._mv_blocks(40, 4000); kc = cld(4000, nkb)
        ref = [sum(sum((B[i, k] * z[k] for k in (b - 1) * kc + 1 : min(b * kc, 4000)); init=zero(Float64x2)) for b in 1:nkb) for i in 1:40]
        @test nkb > 1 && B * z == ref
    finally
        HP.set_matmul!(old)
    end
end
