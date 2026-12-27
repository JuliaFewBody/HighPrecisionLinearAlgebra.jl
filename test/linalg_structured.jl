@testset "LinearAlgebra integration: symmetric and triangular" begin
    wraps = (A -> Symmetric(A, :U), A -> Symmetric(A, :L), A -> Hermitian(A, :L), UpperTriangular, LowerTriangular,
             UnitUpperTriangular, UnitLowerTriangular)
    # reference at 4·bits from the dense matrices (structural zeros and unit diagonals written out)
    ex(A, B, bits) = setprecision(() -> BigFloat.(Matrix(A)) * BigFloat.(Matrix(B)), BigFloat, 4bits)
    function err(C, R, bits)        # largest error relative to the largest reference element, in units of 2^-bits
        setprecision(BigFloat, 4bits) do
            Float64(maximum(abs.(BigFloat.(C) .- R)) / max(maximum(abs.(R)), floatmin(Float64)) * BigFloat(2)^bits)
        end
    end
    old = HP.set_matmul!(:auto)
    try
        for (T, bits) in ((Float64x2, 106), (Float64x4, 212), (BigFloat, 300))
            setprecision(BigFloat, T === BigFloat ? bits : 256) do
                for n in (1, 7, 90, 300)
                    P = T.(randn(n, n)); B = T.(randn(n, 5)); x = T.(randn(n)); D = T.(randn(n, n))
                    for w in wraps
                        S = w(P)
                        @test err(S * B, ex(S, B, bits), bits) < 8n
                        @test err(S * D, ex(S, D, bits), bits) < 8n
                        @test err(D * S, ex(D, S, bits), bits) < 8n
                        @test err(S * S, ex(S, S, bits), bits) < 8n
                        @test err(transpose(D) * S, ex(transpose(D), S, bits), bits) < 8n
                        y = S * x
                        @test y isa Vector{T} && err(y, vec(ex(S, reshape(x, n, 1), bits)), bits) < 8n
                        y0 = T.(randn(n)); y1 = T === BigFloat ? [BigFloat(v) for v in y0] : copy(y0)
                        mul!(y1, S, x, 2.5, -0.5)
                        r = setprecision(() -> 2.5 .* vec(ex(S, reshape(x, n, 1), bits)) .- 0.5 .* BigFloat.(y0), BigFloat, 4bits)
                        @test err(y1, r, bits) < 16n
                        C0 = T.(randn(n, 5)); C1 = T === BigFloat ? [BigFloat(v) for v in C0] : copy(C0)
                        mul!(C1, S, B, -1, 1)
                        @test err(C1, setprecision(() -> BigFloat.(C0) .- ex(S, B, bits), BigFloat, 4bits), bits) < 16n
                    end
                end
            end
        end
        # the vector product adds each row's terms in increasing k (the same bits as a plain left-to-right sum)
        P = Float64x2.(randn(40, 40)); x = Float64x2.(randn(40))
        for w in wraps
            S = w(P)
            @test S * x == Float64x2[sum((HP._st_el(S, i, k, zero(Float64x2), one(Float64x2)) * x[k] for k in 1:40); init=zero(Float64x2)) for i in 1:40]
        end
        A = Float64x2.(randn(20, 20))
        @test_throws ArgumentError mul!(A, Symmetric(A), Float64x2.(randn(20, 20)))
        @test_throws DimensionMismatch Symmetric(A) * Float64x2.(randn(3, 3))
        HP.set_matmul!(:generic)
        @test Symmetric(A) * A ≈ Matrix(Symmetric(A)) * A
        HP.set_matmul!(:auto)
        amb = filter(p -> any(m -> m.module === HighPrecisionLinearAlgebra, p), Test.detect_ambiguities(HighPrecisionLinearAlgebra, LinearAlgebra))
        isempty(amb) || foreach(println, amb)
        @test isempty(amb)
    finally
        HP.set_matmul!(old)
    end
end

@testset "LinearAlgebra integration: triangular solves" begin
    # normwise backward error ‖A x − b‖ / (‖A‖ ‖x‖) in units of 2^-bits, at 4·bits
    function berr(A, x, b, bits)
        setprecision(BigFloat, 4bits) do
            Ab = BigFloat.(Matrix(A)); xb = reshape(BigFloat.(x), size(x, 1), :); bb = reshape(BigFloat.(b), size(b, 1), :)
            Float64(opnorm(Ab * xb - bb, Inf) / (opnorm(Ab, Inf) * opnorm(xb, Inf)) * BigFloat(2)^bits)
        end
    end
    wraps = (UpperTriangular, LowerTriangular, UnitUpperTriangular, UnitLowerTriangular)
    old = HP.set_matmul!(:auto)
    try
        for (T, bits) in ((Float64x2, 106), (Float64x4, 212), (BigFloat, 300))
            setprecision(BigFloat, T === BigFloat ? bits : 256) do
                for n in (1, 7, 90, 300)
                    P = T.(randn(n, n) ./ sqrt(n)) + 2I          # well conditioned triangles
                    b = T.(randn(n)); B = T.(randn(n, 5))
                    for w in wraps
                        A = w(P)
                        x = A \ b
                        @test x isa Vector{T} && berr(A, x, b, bits) < 4n + 8
                        X = A \ B
                        @test X isa Matrix{T} && berr(A, X, B, bits) < 4n + 8
                        b1 = T === BigFloat ? [BigFloat(v) for v in b] : copy(b)
                        ldiv!(A, b1)
                        @test berr(A, b1, b, bits) < 4n + 8
                        bb = T.(randn(2n)); bb[1:2:end] .= b; C = similar(B)
                        @test berr(A, ldiv!(view(similar(bb), 1:2:2n), A, view(bb, 1:2:2n)), b, bits) < 4n + 8
                        @test berr(A, ldiv!(C, A, B), B, bits) < 4n + 8
                        HP.set_matmul!(:generic); xg = A \ b; HP.set_matmul!(:auto)
                        @test berr(A, xg, b, bits) < 4n + 8
                    end
                end
            end
        end
        setprecision(BigFloat, 200) do                     # BigFloat: new objects, the old ones keep their values
            P = BigFloat.(randn(40, 40) ./ sqrt(40)) + 2I; u = BigFloat(7); b = fill(u, 40)
            x = UpperTriangular(P) \ b
            @test u == 7 && x[1] !== x[2] && precision(x[3]) == 200
            ldiv!(LowerTriangular(P), b)
            @test u == 7 && b[1] !== b[2]
        end
        P = Float64x2.(randn(20, 20)); P[5, 5] = 0
        @test_throws SingularException UpperTriangular(P) \ Float64x2.(randn(20))
        @test_throws SingularException ldiv!(LowerTriangular(P), Float64x2.(randn(20, 3)))
        @test UnitUpperTriangular(P) \ ones(Float64x2, 20) isa Vector{Float64x2}
        @test_throws DimensionMismatch UpperTriangular(P) \ Float64x2.(randn(3))
        amb = filter(p -> any(m -> m.module === HighPrecisionLinearAlgebra, p), Test.detect_ambiguities(HighPrecisionLinearAlgebra, LinearAlgebra))
        isempty(amb) || foreach(println, amb)
        @test isempty(amb)
    finally
        HP.set_matmul!(old)
    end
end

@testset "LU and QR" begin
    for T in (BigFloat, Float64x4)
        T === BigFloat && setprecision(BigFloat, 320)
        n = 200
        A0 = T === BigFloat ? rand(BigFloat, n, n) .- 0.5 : T.(randn(n, n))
        F = fresh(A0); ipiv, info = lu_ozaki!(F)
        @test info == 0 && ipiv == lu(A0).ipiv
        p = collect(1:n); for j in 1:n; p[j], p[ipiv[j]] = p[ipiv[j]], p[j]; end
        @test fro(A0[p, :] - Matrix(UnitLowerTriangular(F)) * Matrix(UpperTriangular(F))) <= 100n * eps(T) * fro(A0)
        b = A0[:, 1] .+ 1; x = lu_solve!(fresh(b), F, ipiv)
        @test fro(A0 * x - b) <= 1e4 * eps(T) * fro(b)
        for (m, k) in ((n, n), (250, 120))
            A1 = A0[1:min(m, n), 1:k]; m > n && (A1 = vcat(A1, A0[1:m-n, 1:k]))
            G = fresh(A1); Tm = qr_ozaki!(G)
            Q = qr_Q(G, Tm); R = triu(G[1:k, :])
            @test fro(A1 - Q * R) <= 100k * eps(T) * fro(A1)
            @test fro(Q' * Q - I) <= 100k * eps(T)
            @test maximum(abs, abs.(qr(A1).R) - abs.(R)) <= 1e3 * eps(T) * fro(A1)
        end
    end
    setprecision(BigFloat, 320)
    S = rand(BigFloat, 5, 5) .- 0.5; S[:, 3] .= 0
    @test lu_ozaki!(fresh(S))[2] == 3
end
