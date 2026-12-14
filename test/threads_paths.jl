# Paths whose behaviour depends on the number of Julia threads (docs/design/threads_paths.md; REMAINING T9, 2026-12-12).
# Until 19:37 `Pkg.test()` ran every test with 1 thread. Here each side is forced without relying on this process's
# thread count: the overrides (`set_matmul!`, `_LA_CHOL_LEFT1`/`_LA_CHOL_LEFT4`/`_LA_CHOL_LEFT`), or a subprocess with the other count
# (-t 4 from a 1-thread run, -t 1 otherwise). Where the bits differ by design (the plain product splitting the inner
# dimension, the QR leaf's team; design/qr_bits_threads.md) the checks are of accuracy at the type's u.
module ThreadsPaths
using Test, HighPrecisionLinearAlgebra, MultiFloats, LinearAlgebra, Random
const H = HighPrecisionLinearAlgebra

u(::Type{BigFloat}) = BigFloat(2)^(1 - precision(BigFloat))
u(::Type{T}) where {T} = Float64(eps(T))
bits(X::AbstractArray{BigFloat}) = hash(map(x -> (precision(x), string(x)), X))
bits(X::AbstractArray) = hash(map(x -> x._limbs, X))
ref_prod(A, B) = setprecision(BigFloat, 4 * 256) do       # A B in 1024 bits, by the plain loop
    [sum(BigFloat(A[i, k]) * BigFloat(B[k, j]) for k in axes(A, 2)) for i in axes(A, 1), j in axes(B, 2)]
end
# |C − A B| ≤ c · K · u · (|A| |B|) elementwise (the plain product's bound; the Ozaki product is well inside it)
function prod_ok(C, A, B, T; sub=false, C0=nothing)
    R = ref_prod(A, B); sub && (R = -R); C0 === nothing || (R = BigFloat.(C0) .+ R)
    S = ref_prod(abs.(A), abs.(B))
    all(abs(BigFloat(C[i]) - R[i]) <= 4 * size(A, 2) * u(T) * (S[i] + abs(R[i])) for i in eachindex(C))
end

# Results whose bits do not depend on the thread count by design: compared across processes.
function stable_results()
    out = Pair{String,UInt}[]
    # the Ozaki product: exact sums of residues and one rounding
    for (T, pr, M, N, K) in ((Float64x3, 0, 80, 64, 64), (BigFloat, 212, 8, 8, 400))
        setprecision(BigFloat, pr > 0 ? pr : precision(BigFloat)) do
            Random.seed!(M + K); A = T.(randn(M, K)); B = T.(randn(K, N))
            old = set_matmul!(:ozaki); C = try A * B finally set_matmul!(old) end
            push!(out, "ozaki $T $M×$N×$K" => bits(C))
        end
    end
    # the plain product when the threads split the columns of C (not the inner dimension): the same sums in order
    Random.seed!(7); A = Float64x3.(randn(40, 40)); B = Float64x3.(randn(40, 40)); C = zeros(Float64x3, 40, 40)
    gemm_mt!(C, A, B); push!(out, "gemm_mt! columns" => bits(C))
    # LU (the sub-panel team splits only the pivot search and the rows; design/t1_lu.md)
    if H.has_sme()
        Random.seed!(5); A = Float64x2.(randn(300, 300)) .+ Float64x2.(randn(300, 300)) .* 2.0^-60
        F = lu!(copy(A)); push!(out, "lu Float64x2 300" => hash((bits(F.factors), F.ipiv)))
    end
    append!(out, lu_results())
    append!(out, refine_results())
    out
end

# LU and what is built on it. The recursive path (min(m, n) < 256 here) chooses the method of each trailing product by
# `matmul_time`, which depends on the thread count, so with `:auto` its bits may differ (Float64x4 n = 200, BigFloat
# 256 bits n = 60; docs/design/threads_paths.md, 23:58). With the products forced to one method the rest (the
# sub-panel team, the row swaps, the triangular solves split by columns) gives the same bits. The left-looking path
# (n ≥ 256, SME) uses no `_gemm!`: the same bits with `:auto`.
function lu_results()
    out = Pair{String,UInt}[]
    for mode in (:ozaki, :naive), (T, pin, pr, m, n) in ((Float64x4, 0, 0, 120, 120), (BigFloat, 512, 256, 60, 60),
                                                          (Float64x2, 0, 0, 90, 140), (BigFloat, 256, 256, 140, 90))
        A = setprecision(BigFloat, pin > 0 ? pin : precision(BigFloat)) do
            Random.seed!(m + 7n); T.(randn(m, n)) .+ T.(randn(m, n)) .* T(2.0^-60)
        end
        old = set_matmul!(mode)
        try
            setprecision(BigFloat, pr > 0 ? pr : precision(BigFloat)) do
                F = lu(A); k = "lu $mode $T $pin/$pr $m×$n"
                push!(out, k => hash((bits(F.factors), F.ipiv)))
                if m == n
                    Random.seed!(n); b = T.(randn(n))
                    push!(out, "det, \\, inv: " * k => hash((bits([det(A)]), bits(A \ b), bits(inv(A)))))
                end
            end
        finally
            set_matmul!(old)
        end
    end
    if H.has_sme()
        for (T, pr) in ((Float64x4, 0), (BigFloat, 256))
            setprecision(BigFloat, pr > 0 ? pr : precision(BigFloat)) do
                Random.seed!(300); A = T.(randn(300, 300)) .+ T.(randn(300, 300)) .* T(2.0^-60)
                F = lu(A); push!(out, "lu :left $T 300" => hash((bits(F.factors), F.ipiv, bits([det(F)]))))
            end
        end
    end
    out
end

"Product of two Householder reflectors (n × n), by elementwise operations and Ozaki products only."
function reflect2(::Type{T}, n, seed) where {T}
    Random.seed!(seed); Q = Matrix{T}(I, n, n)
    for _ in 1:2
        v = T.(randn(n)); Q = H.mul_ozaki(Q, Matrix{T}(I, n, n) - (2 / sum(abs2, v)) * (v * v'))
    end
    Q
end

# eigen_refine and svd_refine with every product by the Ozaki scheme (the same bits for any thread count) on matrices made
# the same way. Their Float64 norms (`_colreduce`) fold the columns in order (21:02), so the iterations, the clusters and
# the bits do not depend on the thread count either. Graded values 10^(−k/2): a cluster of 66 (66² ≥ 4096, so threaded
# norms in the cluster's problem, which is scaled by its `_frob`); with the per-thread partial sums before, its bits
# differed between 1 and 4 threads (docs/design/threads_paths.md, 21:02).
function refine_results()
    out = Pair{String,UInt}[]; T = Float64x2; n = 80
    old = set_matmul!(:ozaki)
    try
        Random.seed!(3); G = T.(randn(n, n)); d = T.([10.0^(-k / 2) for k in 0:n-1])
        Q = reflect2(T, n, 7); Ag = Q * (Diagonal(d) * Q'); Ag = (Ag + Ag') / 2
        Random.seed!(64); N = T.(randn(64, 64))     # with the partial sums before, 1 ulp apart between 1 and 4 threads
        push!(out, "_frob, _offdiag_frob, _maxabs" => hash((H._frob(N), H._offdiag_frob(N), H._maxabs(N))))
        for (name, A) in (("random", G + G'), ("graded", Ag))
            λ, X, info = eigen_refine(A)
            push!(out, "eigen_refine $name iterations" => UInt(info.iters), "eigen_refine $name clusters" => UInt(info.clusters),
                  "eigen_refine $name bits" => hash((bits(λ), bits(X))))
        end
        U, σ, V, info = svd_refine(reflect2(T, n, 12) * (Diagonal(d) * reflect2(T, n, 13)'))
        push!(out, "svd_refine graded iterations" => UInt(info.iters), "svd_refine graded bits" => hash((bits(U), bits(σ), bits(V))))
    finally
        set_matmul!(old)
    end
    out
end

# Checks of the paths taken only with several threads (run here, or in the -t 4 subprocess of a 1-thread run).
function several_threads()
    nt = Threads.nthreads()
    @testset "several threads ($nt): the paths that 1 thread never takes" begin
        @test nt > 1
        # gemm_mt!: small C and a long inner dimension: K split into nt partial sums (other rounding, same bound)
        M1, N, K = 4, 1, 4000                             # N < nt, M1 < 4 nt, M1 N K ≥ _MIN_WORK
        @test N < nt && M1 < 4nt && M1 * N * K >= H._MIN_WORK
        for (T, pr) in ((Float64x2, 0), (Float64x4, 0), (BigFloat, 212))
            setprecision(BigFloat, pr > 0 ? pr : precision(BigFloat)) do
                Random.seed!(K); A = T.(randn(M1, K)); B = T.(randn(K, N))
                C = H.fresh(zeros(T, M1, N)); gemm_mt!(C, A, B); @test prod_ok(C, A, B, T)
                C0 = T.(randn(M1, N)); C = H.fresh(C0); gemm_mt!(C, A, B; sub=true); @test prod_ok(C, A, B, T; sub=true, C0)
            end
        end
        # the QR leaf with a team of tasks (rows split, partial sums): as the recursive panel within rounding
        for (T, pr) in ((Float64x2, 0), (BigFloat, 212))
            setprecision(BigFloat, pr > 0 ? pr : precision(BigFloat)) do
                m, w = 300, 8; Random.seed!(m + w); P = T.(randn(m, w))
                @test clamp(m * w ÷ H._lu_work_unit(P), 1, nt) > 1
                A1 = H.fresh(P); A2 = H.fresh(P); T1 = H._zeros_like(P, w, w); T2 = H._zeros_like(P, w, w)
                H._bf_inside(() -> H._geqr2_team!(A1, T1)); H._bf_inside(() -> H._geqrt3!(A2, T2))
                e = 1e3 * u(T)
                @test maximum(abs.(triu(A1[1:w, :]) - triu(A2[1:w, :]))) <= e * maximum(abs.(A2))
                @test maximum(abs.(tril(A1, -1) - tril(A2, -1))) <= e * max(1, maximum(abs.(tril(A2, -1))))
                @test maximum(abs.(triu(T1) - triu(T2))) <= e * max(1, maximum(abs.(triu(T2))))
                # the team and the chunks with the caller taking the work (`_HELP_FIRST[]`, `_CHUNK_HELP[]`) or waiting:
                # the same bits, also while the other threads are busy
                A3 = H.fresh(P); T3 = H._zeros_like(P, w, w)
                try H._HELP_FIRST[] = false; H._bf_inside(() -> H._geqr2_team!(A3, T3)) finally H._HELP_FIRST[] = true end
                @test isequal(A1, A3) && isequal(T1, T3)
                busy = Threads.Atomic{Bool}(true)
                hogs = [Threads.@spawn(while busy[]; ccall(:jl_cpu_pause, Cvoid, ()); GC.safepoint(); end) for _ in 1:nt-1]
                A4 = H.fresh(P); T4 = H._zeros_like(P, w, w)
                try H._bf_inside(() -> H._geqr2_team!(A4, T4)) finally busy[] = false; foreach(wait, hogs) end
                @test isequal(A1, A4) && isequal(T1, T4)
                X = T.(randn(40, 64)); Y = T.(randn(64, 2nt)); @test 40 * 64 * 2nt >= H._MIN_WORK
                C1 = H.fresh(zeros(T, 40, 2nt)); C2 = H.fresh(zeros(T, 40, 2nt))
                gemm_mt!(C1, X, Y); try H._CHUNK_HELP[] = true; gemm_mt!(C2, X, Y) finally H._CHUNK_HELP[] = false end
                @test isequal(C1, C2)
                # only in a scope (`_CHUNK_SCOPE`, the panels of `method=:left`), with each way of waiting (`_HELP_WAIT[]`)
                for w in 0:2
                    C3 = H.fresh(zeros(T, 40, 2nt))
                    w0 = H._HELP_WAIT[]
                    try H._HELP_WAIT[] = w; Base.ScopedValues.with(() -> gemm_mt!(C3, X, Y), H._CHUNK_SCOPE => true) finally H._HELP_WAIT[] = w0 end
                    @test isequal(C1, C3)
                end
            end
        end
        # `_colreduce`: the threads compute f(j) only, folded in column order as with 1 thread
        Random.seed!(9); A = Float64x2.(randn(100, 100)); f = j -> sum(x -> Float64(x)^2, view(A, :, j); init=0.0)
        @test H._colreduce(f, +, A, 0.0) === foldl(+, (f(j) for j in 1:100); init=0.0)
        # the left-looking SME QR with its tasks (`_qr_seq()` false) and in order (`_QR_SEQ[]`, `_QR_FUSE[]` false): the same bits
        if H.has_sme()
            @test !H._qr_seq()
            for (T, pr, m, n) in ((Float64x2, 0, 300, 260), (BigFloat, 212, 200, 160))
                setprecision(BigFloat, pr > 0 ? pr : precision(BigFloat)) do
                    Random.seed!(21); A = T.(randn(m, n)) .+ T.(randn(m, n)) .* T(2.0^-60)
                    F1 = H.fresh(A); T1 = qr_ozaki!(F1; method=:left)
                    F2 = H.fresh(A); T2 = try H._QR_SEQ[] = true; H._QR_FUSE[] = false; qr_ozaki!(F2; method=:left) finally H._QR_SEQ[] = false; H._QR_FUSE[] = true end
                    @test isequal(F1, F2) && isequal(T1, T2)
                    # the panel's products with the caller taking the chunks (`_PANEL_HELP[]`) or not: the same bits
                    F3 = H.fresh(A); T3 = try H._PANEL_HELP[] = !H._PANEL_HELP[]; qr_ozaki!(F3; method=:left) finally H._PANEL_HELP[] = !H._PANEL_HELP[] end
                    @test isequal(F1, F3) && isequal(T1, T3)
                    # a late task 4 (the residues of A's columns from panel 3 on): the same bits (task 2 of step 2 read
                    # its scales before waiting for it: panel 3 was garbage, 2026-12-13 01:06)
                    F5 = H.fresh(A); T5 = try H._QR_LATE_A[] = 0.05; qr_ozaki!(F5; method=:left) finally H._QR_LATE_A[] = 0.0 end
                    @test isequal(F1, F5) && isequal(T1, T5)
                    # a late task 1 (T, S and the residues of T; awaited through `tprev` and `sready`) and a late release of
                    # the rows no product reads (`_qr_release!`): the same bits (2026-12-13 01:36)
                    F6 = H.fresh(A); T6 = try H._QR_LATE_T[] = 0.02; qr_ozaki!(F6; method=:left) finally H._QR_LATE_T[] = 0.0 end
                    @test isequal(F1, F6) && isequal(T1, T6)
                    F7 = H.fresh(A); T7 = try H._QR_LATE_REL[] = 0.05; qr_ozaki!(F7; method=:left) finally H._QR_LATE_REL[] = 0.0 end
                    @test isequal(F1, F7) && isequal(T1, T7)
                end
            end
        end
    end
end

"The subprocess: print the stable results; with several threads also run `several_threads()`."
function child()
    Threads.nthreads() > 1 && several_threads()
    for (k, h) in stable_results(); println("STABLE\t", k, "\t", h); end
end
end # module ThreadsPaths

if get(ENV, "HPLA_TP_CHILD", "") != "1"

# The product method: `matmul_method` (through `matmul_time`) uses `Threads.nthreads()`, so the same shape gets the
# Ozaki product with 1 thread and the plain product with 4 (design/qr_bits_threads.md). Both are forced here in the
# products and in the factorizations that call them inside (`_gemm!`).
@testset "threads: the Ozaki and the plain product, also inside QR, LU, Cholesky" begin
    TP = ThreadsPaths
    for (T, pr, M, N, K) in ((BigFloat, 212, 8, 8, 400), (Float64x3, 0, 80, 64, 64), (Float64x4, 0, 32, 32, 80))
        setprecision(BigFloat, pr > 0 ? pr : precision(BigFloat)) do
            Random.seed!(M + K); A = T.(randn(M, K)); B = T.(randn(K, N))
            for mode in (:ozaki, :naive)
                old = set_matmul!(mode); C = try A * B finally set_matmul!(old) end
                @test TP.prod_ok(C, A, B, T)
            end
        end
    end
    for (T, pr, n) in ((Float64x3, 0, 150), (BigFloat, 212, 100))
        setprecision(BigFloat, pr > 0 ? pr : precision(BigFloat)) do
            Random.seed!(n); A0 = T.(randn(n, n)); G = T.(randn(n, n)); S = G * G' + n * I
            e = TP.u(T); s = fro(A0)
            for mode in (:ozaki, :naive)
                old = set_matmul!(mode)
                try
                    A = HP.fresh(A0); Tm = qr_ozaki!(A); Q = qr_Q(A, Tm); R = triu(A)
                    @test fro(Q * R - A0) <= 100n * e * s && fro(Q' * Q - I) <= 100n * e
                    F = lu(A0); @test fro(F.L * F.U - A0[F.p, :]) <= 100n * e * s
                    C = cholesky(Symmetric(S, :L)); @test fro(C.L * C.L' - S) <= 100n * e * fro(S)
                finally
                    set_matmul!(old)
                end
            end
        end
    end
end

# `cholesky` from n = 128 uses `chol_lower_crt_left!` with 1 thread, from 300 with 2–4, from 600 with more
# (`_chol_left_from()`). All thresholds set here, so both routines run in any process (the 1-thread subprocess of factor_review.jl checks the rule).
@testset "threads: cholesky's left-looking threshold, both sides" begin
    Random.seed!(4); G = randn(200, 200); A = Float64x2.(G * G' + 200I)
    Lc = copy(A); @test chol_lower_crt_left!(Lc); Lo = copy(A); @test chol_lower_ozaki!(Lo)
    o1, o4, o8 = HP._LA_CHOL_LEFT1[], HP._LA_CHOL_LEFT4[], HP._LA_CHOL_LEFT[]
    try
        for (from, Lr) in ((128, Lc), (600, Lo))
            HP._LA_CHOL_LEFT1[] = from; HP._LA_CHOL_LEFT4[] = from; HP._LA_CHOL_LEFT[] = from
            @test HP._chol_left_from() == from
            C = cholesky(Symmetric(A, :L))
            @test all(C.L[i, j] == Lr[i, j] for j in 1:200 for i in j:200)
            @test fro(C.L * C.L' - A) <= 1e3 * eps(Float64x2) * fro(A)
        end
    finally
        HP._LA_CHOL_LEFT1[] = o1; HP._LA_CHOL_LEFT4[] = o4; HP._LA_CHOL_LEFT[] = o8
    end
    nt = Threads.nthreads(); @test HP._chol_left_from() == (nt == 1 ? 128 : nt <= 4 ? 300 : 600)
end

# `_colreduce` (the Float64 norms and maxima that drive eigen_refine's and svd_refine's δ, clusters and stopping): f(j)
# per column (threaded from 4096 elements), folded in column order: the bits of the 1-thread fold, and within the bound of
# recursive summation (each square goes through at most 2n + 1 roundings) of a 256-bit reference.
@testset "threads: _colreduce (the Float64 norms of the refinements)" begin
    for (T, pr, n) in ((Float64x2, 0, 100), (BigFloat, 212, 70))
        setprecision(BigFloat, pr > 0 ? pr : precision(BigFloat)) do
            Random.seed!(n); A = T.(randn(n, n)) .* T.(exp2.(rand(-20:20, n, n)))
            @test length(A) >= 4096
            f = j -> sum(x -> Float64(x)^2, view(A, :, j); init=0.0)
            @test HP._colreduce(f, +, A, 0.0) === foldl(+, (f(j) for j in 1:n); init=0.0)
            r1, r2 = setprecision(BigFloat, 256) do
                sq = [BigFloat(Float64(A[i, j]))^2 for i in 1:n, j in 1:n]
                sqrt(sum(sq)), sqrt(sum(sq[i, j] for j in 1:n for i in 1:n if i != j))
            end
            @test abs(HP._frob(A) - r1) <= (n + 3) * eps(Float64) * r1
            @test abs(HP._offdiag_frob(A) - r2) <= (n + 3) * eps(Float64) * r2
            @test HP._maxabs(A) === maximum(x -> abs(Float64(x)), A)
        end
    end
end

# The other thread count in a subprocess: with 1 thread here, -t 4 runs the several-thread paths; either way the
# results that must not depend on the thread count are compared.
@testset "threads: the other thread count (subprocess)" begin
    TP = ThreadsPaths
    Threads.nthreads() > 1 && TP.several_threads()
    other = Threads.nthreads() == 1 ? 4 : 1
    code = "using Test, HighPrecisionLinearAlgebra, MultiFloats, LinearAlgebra, Random; include($(repr(@__FILE__))); ThreadsPaths.child()"
    cmd = addenv(`$(Base.julia_cmd()) -t $other --project=$(Base.active_project()) --startup-file=no -e $code`, "HPLA_TP_CHILD" => "1")
    out = read(cmd, String)
    theirs = Dict(String(p[2]) => parse(UInt, p[3]) for p in (split(l, '\t') for l in split(out, '\n')) if length(p) == 3 && p[1] == "STABLE")
    mine = TP.stable_results()
    @test length(theirs) == length(mine) >= 3
    for (k, h) in mine
        @test get(theirs, k, nothing) == h
    end
end

end # HPLA_TP_CHILD
