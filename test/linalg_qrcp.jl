# LinearAlgebra's pivoted QR (`qr(A, ColumnNorm())`, and `A \\ b` for non-square A) on MultiFloat and BigFloat matrices:
# Float64 pivots, `qr_ozaki!`, and the generic pivoted loop on the columns Float64 cannot order (src/factor/ldiv.jl, 2026-12-12).
@testset "LinearAlgebra pivoted QR through the package" begin
    setprecision(BigFloat, 212) do
        nonincr(F) = (d = abs.(diag(F.R)); all(d[j+1] <= d[j] * (1 + 1e-8) for j in 1:length(d)-1))
        for T in (Float64x2, Float64x4, BigFloat), (m, n) in ((12, 7), (90, 40), (40, 90), (300, 130))
            Random.seed!(m + n); A = T.(rand(m, n) .- 0.5); b = T.(rand(m)); B = T.(rand(m, 3))
            A0 = T === BigFloat ? deepcopy(A) : copy(A)
            F = qr(A, ColumnNorm())
            @test A == A0
            @test F isa LinearAlgebra.QRPivoted{T}
            @test isperm(F.p) && nonincr(F)
            tol = 100 * max(m, n) * eps(T)
            @test opnorm(Matrix(F.Q) * F.R - A[:, F.p], 1) <= tol * opnorm(A, 1)
            x = A \ b; X = A \ B
            old = set_matmul!(:generic); xg = try A \ b finally set_matmul!(old) end
            c = Float64(cond(Float64.(A)))
            @test norm(x - xg, Inf) <= 10 * c * tol * norm(xg, Inf)
            @test norm(X[:, 2] - A \ B[:, 2], Inf) <= 10 * c * tol * norm(X[:, 2], Inf)
            if m > n                                                  # least squares: Aᵀ (A x − b) = 0
                @test norm(A' * (A * x - b), Inf) <= 10 * c * tol * opnorm(A, Inf)^2 * norm(x, Inf)
            else                                                      # consistent, and the minimum-norm solution
                @test norm(A * x - b, Inf) <= 10 * c * tol * opnorm(A, Inf) * norm(x, Inf)
            end
        end
        # wide A: the minimum-norm solution through `qr_ozaki!` of Mᵀ, from `qr(A)` and from `qr(A, ColumnNorm())`
        for T in (Float64x2, Float64x4, BigFloat), (m, n) in ((20, 33), (70, 160))
            Random.seed!(m * n); A = T.(rand(m, n) .- 0.5); b = T.(rand(m)); B = T.(rand(m, 4))
            b0 = T === BigFloat ? deepcopy(b) : copy(b)
            old = set_matmul!(:generic)
            xg, Xg, xng = try (A \ b, A \ B, qr(A) \ b) finally set_matmul!(old) end
            x = A \ b; X = A \ B; xn = qr(A) \ b
            @test b == b0 && length(x) == n && size(X) == (n, 4)
            c = Float64(cond(Float64.(A))); tol = 100 * c * n * eps(T)
            @test norm(x - xg, Inf) <= tol * norm(xg, Inf)
            @test norm(X - Xg, Inf) <= tol * norm(Xg, Inf)
            @test norm(xn - xng, Inf) <= tol * norm(xng, Inf)
            @test norm(A * X - B, Inf) <= tol * opnorm(A, Inf) * norm(X, Inf)
            # minimum norm: x lies in the row space of A (x = Aᵀ w)
            w = (A * A') \ (A * x); @test norm(x - A' * w, Inf) <= tol * c * norm(x, Inf)
            Xb = T === BigFloat ? [BigFloat(0) for _ in 1:n, _ in 1:2] : zeros(T, n, 2); Xb[1:m, :] = B[:, 1:2]
            ldiv!(qr(A, ColumnNorm()), Xb); @test norm(Xb - Xg[:, 1:2], Inf) <= tol * norm(Xg, Inf)
        end
        # numerical rank 30 (in the element type) of 120×60: Float64 orders 30 columns, the generic loop the rest
        for T in (Float64x2, BigFloat)
            Random.seed!(5); A = T.(rand(120, 30) .- 0.5) * T.(rand(30, 60) .- 0.5)
            F = qr(A, ColumnNorm())
            @test nonincr(F) || maximum(abs.(diag(F.R))[31:end]) <= 1e4 * eps(T) * abs(F.R[1, 1])
            @test abs(F.R[30, 30]) > 1e-6 * abs(F.R[1, 1])
            @test maximum(abs.(diag(F.R))[31:end]) <= 1e4 * eps(T) * abs(F.R[1, 1])
            @test opnorm(Matrix(F.Q) * F.R - A[:, F.p], 1) <= 1e4 * eps(T) * opnorm(A, 1)
        end
        # condition 1e25 (beyond Float64): singular values 1 … 1e−25, the last ones ordered in the element type
        T = Float64x4; Random.seed!(7); m, n = 150, 60
        U = Matrix(qr(T.(rand(m, n) .- 0.5)).Q); V = Matrix(qr(T.(rand(n, n) .- 0.5)).Q)
        A = U * Diagonal(T(10) .^ range(0, -25, length=n)) * V'
        F = qr(A, ColumnNorm())
        @test opnorm(Matrix(F.Q) * F.R - A[:, F.p], 1) <= 1e4 * eps(T) * opnorm(A, 1)
        x0 = T.(rand(n)); x = A \ (A * x0)
        @test norm(x - x0, Inf) <= 1e28 * eps(T) * norm(x0, Inf)
    end
end
