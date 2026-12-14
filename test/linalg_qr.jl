# LinearAlgebra's qr!/qr on MultiFloat and BigFloat matrices go to qr_ozaki! (src/factor/ldiv.jl, 2026-12-12).
@testset "LinearAlgebra qr through qr_ozaki!" begin
    setprecision(BigFloat, 212) do
        for T in (Float64x2, Float64x4, BigFloat), (m, n) in ((40, 40), (300, 300), (330, 270), (120, 70), (70, 120), (8, 8))
            T === BigFloat && m >= 300 && continue           # (the generic Q of BigFloat is slow; the view below covers 300)
            A = T.(rand(m, n) .- 0.5); A0 = T === BigFloat ? deepcopy(A) : copy(A)
            F = qr(A)
            @test F isa LinearAlgebra.QR{T}
            @test A == A0                                     # the input (and, for BigFloat, its element objects) unchanged
            tol = 100 * max(m, n) * eps(T)
            Q = Matrix(F.Q); R = F.R
            @test opnorm(Q * R - A, 1) <= tol * opnorm(A, 1)
            @test opnorm(Q' * Q - I, 1) <= tol
            @test istriu(R)
            if m >= n                                         # least squares: the residual is orthogonal to the columns
                b = T.(rand(m)); x = F \ b
                @test norm(A' * (A * x - b), Inf) <= tol * opnorm(A, Inf)^2 * (norm(x, Inf) + norm(b, Inf)) * 10
                if max(m, n) <= 120                           # the same solution as LinearAlgebra's unblocked QR
                    G = LinearAlgebra.qrfactUnblocked!(T === BigFloat ? deepcopy(A) : copy(A)); xg = G \ b
                    @test norm(x - xg, Inf) <= tol * cond(Float64.(A))^2 * norm(xg, Inf) * 10
                end
            end
        end
        for T in (Float64x2, BigFloat)                        # qr! factors in place, also on a strided view
            B = T.(rand(600, 300) .- 0.5); V = view(B, 1:2:600, :); A = copy(V)
            F = qr!(V)
            @test F.factors === V
            @test opnorm(Matrix(F.Q) * F.R - A, 1) <= 100 * 300 * eps(T) * opnorm(A, 1)
        end
        for T in (Float64x2, Float64x4, BigFloat), (m, n) in ((150, 120), (120, 150), (300, 300))   # F.Q, F.Q' on vectors and matrices
            T === BigFloat && m == 300 && continue
            A = T.(rand(m, n) .- 0.5); F = qr(A); Q = F.Q
            b = T.(rand(m)); b0 = T === BigFloat ? deepcopy(b) : copy(b); C = T.(rand(m, 7))
            gen(f, X) = (oldm = set_matmul!(:generic); try f(X) finally set_matmul!(oldm) end)
            for (op, X) in ((x -> Q * x, b), (x -> Q' * x, b), (x -> Q * x, C), (x -> Q' * x, C))
                Y = op(X); Yg = gen(op, X)
                if T === BigFloat
                    @test norm(Y - Yg, Inf) <= 50 * m * eps(T) * norm(X, Inf)
                else
                    @test Y == Yg                              # the same operations as the generic loop
                end
            end
            oldb = HighPrecisionLinearAlgebra._QR_BLOCK_COLS[]  # block reflectors with T rebuilt from τ (forced here)
            try
                HighPrecisionLinearAlgebra._QR_BLOCK_COLS[] = 1
                for (op, X) in ((x -> Q * x, b), (x -> Q' * x, b), (x -> Q * x, C), (x -> Q' * x, C))
                    @test norm(op(X) - gen(op, X), Inf) <= 50 * m * eps(T) * norm(X, Inf)
                end
                @test b == b0
                @test opnorm(Matrix(Q)' * Matrix(Q) - I, 1) <= 50 * m * eps(T)
            finally
                HighPrecisionLinearAlgebra._QR_BLOCK_COLS[] = oldb
            end
            @test b == b0
            bb = copy(b); lmul!(Q', bb)                      # BigFloat: bb shares b's element objects, which stay unchanged
            @test b == b0 && bb != b0
            @test opnorm(Matrix(Q)' * Matrix(Q) - I, 1) <= 50 * m * eps(T)
            if m >= n
                x = F \ b
                @test norm(A' * (A * x - b), Inf) <= 1000 * m * eps(T) * opnorm(A, Inf)^2 * (norm(x, Inf) + norm(b, Inf))
            end
        end
        A = Float64x2.(rand(200, 200) .- 0.5); A[:, 5] .= 0      # a zero column: τ = 0, Q R = A still
        F = qr(A)
        @test opnorm(Matrix(F.Q) * F.R - A, 1) <= 100 * 200 * eps(Float64x2) * opnorm(A, 1)
    end
end
