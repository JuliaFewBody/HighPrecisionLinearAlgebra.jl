# Many matrices at the same time (src/factor/batch.jl).
using WideFloats: WideFloat
@testset "batches of matrices" begin
    H = HighPrecisionLinearAlgebra
    rnd(::Type{T}, m, n) where {T<:Real} = T.(randn(m, n))
    rnd(::Type{Complex{T}}, m, n) where {T} = Complex{T}.(randn(ComplexF64, m, n))
    sizes = (40, 7, 130, 1, 64, 97, 0, 25, 100, 8)
    for T in (Float64x2, Float64x4, WideFloat{6}, WideFloat{11}, BigFloat, Complex{Float64x2}, Complex{Float64x4}, Complex{WideFloat{6}}, Complex{BigFloat})
        As = [rnd(T, n, n) for n in sizes]; LUs = map(copy, As); xs = [rnd(T, n, 2) for n in sizes]; bs = [A * x for (A, x) in zip(As, xs)]
        r = lu_batch!(LUs)
        @test length(r) == length(As) && all(q -> q[2] == 0, r)
        for i in eachindex(As)
            isempty(As[i]) && continue
            y = H.lu_solve!(copy(bs[i]), LUs[i], r[i][1])
            @test Float64(maximum(abs, y - xs[i])) < 1e6 * Float64(eps(real(T)))
            p = collect(1:sizes[i]); for (k, q) in enumerate(r[i][1]); p[k], p[q] = p[q], p[k]; end
            @test Float64(maximum(abs, UnitLowerTriangular(LUs[i]) * UpperTriangular(LUs[i]) - As[i][p, :])) < 1e4 * Float64(eps(real(T)))
        end
    end
    @testset "any function, in order" begin
        As = [rnd(Float64x4, n, n) for n in (30, 90, 50, 110)]; bs = [rnd(Float64x4, size(A, 1), 1)[:, 1] for A in As]
        for (A, b, x) in zip(As, bs, batch_map(\, As, bs)); @test Float64(maximum(abs, A * x - b)) < 1e-50; end
        for (A, F) in zip(As, batch_map(lu, As)); @test Float64(maximum(abs, F.L * F.U - A[F.p, :])) < 1e-54; end
        for (A, F) in zip(As, batch_map(qr, As)); @test Float64(maximum(abs, Matrix(F.Q) * F.R - A)) < 1e-54; end
        Ss = [A * A' for A in As]
        for (A, F) in zip(Ss, batch_map(A -> cholesky(Hermitian(A)), Ss)); @test Float64(maximum(abs, F.L * F.L' - A)) < 1e-52; end
        for (A, B, C) in zip(As, Ss, batch_map(*, As, Ss)); @test Float64(maximum(abs, C - A * B)) < 1e-50; end
        @test batch_map(sum, [ones(i, i) for i in 1:50]) == [i^2 for i in 1:50]
        @test isempty(batch_map(lu, Matrix{Float64x2}[]))
        @test_throws DimensionMismatch batch_map(\, As, bs[1:2])
        @test_throws ErrorException batch_map(A -> size(A, 1) == 50 ? error("stop") : 0, As)
        @test batch_map(A -> sum(batch_map(sum, [A, A])), [ones(3, 3), ones(2, 2)]) == [18, 8]          # a batch within a batch
    end
    @testset "products of pairs ($T)" for T in (Float64x2, Float64x4, BigFloat, WideFloat{6}, Complex{Float64x4}, Complex{WideFloat{6}}, Complex{BigFloat})
        dims = ((30, 40, 20), (90, 70, 80), (5, 5, 5), (64, 100, 33)); As = [rnd(T, m, k) for (m, k, _) in dims]; Bs = [rnd(T, k, n) for (_, k, n) in dims]
        C0 = [rnd(T, m, n) for (m, _, n) in dims]; e = 1e4 * Float64(eps(real(T)))
        for sub in (false, true)
            Cs = deepcopy(C0); @test gemm_ozaki_batch!(Cs, As, Bs; sub) === Cs
            for i in eachindex(Cs); @test Float64(maximum(abs, Cs[i] - (sub ? C0[i] - As[i] * Bs[i] : C0[i] + As[i] * Bs[i]))) < e; end
        end
        P = zeros(T, 20, 20, 3); X = [rnd(T, 20, 20) for _ in 1:3]; gemm_ozaki_batch!([view(P, :, :, i) for i in 1:3], X, reverse(X))            # slices of one array
        @test all(i -> Float64(maximum(abs, P[:, :, i] - X[i] * X[4-i])) < e, 1:3)
        C = zeros(T, 20, 20); gemm_ozaki_batch!([C, C], X[1:2], X[2:3]); @test Float64(maximum(abs, C - X[1] * X[2] - X[2] * X[3])) < e              # the same C twice
        C = zeros(T, 20, 20); D = zeros(T, 20, 20); gemm_ozaki_batch!([C, D], [X[1], C], X[2:3]); @test Float64(maximum(abs, D - X[1] * X[2] * X[3])) < 100e
        S = [zeros(T, 20, 20) for _ in 1:3]; gemm_ozaki_batch!(S, X, X[1]); @test all(i -> Float64(maximum(abs, S[i] - X[i] * X[1])) < e, 1:3)       # one B for all
        @test_throws DimensionMismatch gemm_ozaki_batch!(S, X, X[1:2])
    end
    @testset "one thread within a batch" begin
        @test H._nthreads() == Threads.nthreads() && H._serial(H._nthreads) == 1
        ids = H._serial() do
            ids = Set{Task}(); HighPrecisionLinearAlgebra.@_threads for i in 1:100; push!(ids, current_task()); end; H._foreach_chunk(_ -> push!(ids, current_task()), 1:100)
            @sync for _ in 1:5; HighPrecisionLinearAlgebra.@_spawn push!(ids, current_task()); end
            ids
        end
        @test length(ids) == 1
        w = H._TaskWork(); p = [H._serial(() -> H._with_work(pointer, n), w) for n in (1000, 500, 1000)]
        @test allequal(p) && length(w.w) == 1000
        q = H._serial(w) do
            a = H._with_tmp(() -> pointer(H._tmp(Float64x2, 5, 5))); b = H._with_tmp(() -> (pointer(H._tmp(Float64, 7)), pointer(H._tmp(Int, 7))))
            c = fetch(Threads.@spawn (H._own_work() === nothing, H._nthreads()))                     # a task of the user has no part in the memory
            UInt(a) == UInt(b[1]) && UInt(b[1]) != UInt(b[2]) && c == (true, 1)
        end
        @test q && w.used == 0 && H._tmp(BigFloat, 3) isa Vector{BigFloat}
        hit = zeros(Int, 1000); HighPrecisionLinearAlgebra.@_threads for i in 1:1000; hit[i] += 1; end
        @test all(==(1), hit)
        old = H._BATCH_ALONE[]; H._BATCH_ALONE[] = 1.0                                                   # a large matrix among small ones takes all threads
        try
            @test batch_map(A -> H._nthreads(), [ones(100, 100), ones(2, 2), ones(2, 2)])[1] == Threads.nthreads()
        finally
            H._BATCH_ALONE[] = old
        end
    end
end
