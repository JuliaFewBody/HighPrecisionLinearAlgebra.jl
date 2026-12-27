@testset "SymPacked" begin
    setprecision(BigFloat, 320) do
        M = 150
        X = BigFloat.(randn(M, M)) ./ M; S = fresh(X'X + I); H = BigFloat.(randn(M, M)) ./ 10; H = fresh(H + H')
        Sp = SymPacked(S); Hp = SymPacked(H)
        @test Matrix(Sp) == S && Sp[3, 7] == S[3, 7] && size(Sp) == (M, M)
        @test sizeof(Sp.buf) < Base.summarysize(S) / 2.5
        for f in (chol_lower!, chol_lower_persist!, A -> chol_lower_ozaki!(A; nb=64))
            L = fresh(S); f(L); Lp = fresh(Sp); f(Lp)
            @test all(L[i, j] == Lp[i, j] for j in 1:M for i in j:M)
        end
        L = fresh(S); chol_lower!(L); Lp = fresh(Sp); chol_lower!(Lp)
        b = BigFloat.(randn(M))
        @test llt_solve!(fresh(b), L) == llt_solve!(fresh(b), Lp)
        @test lt_solve!(fresh(b), L) == lt_solve!(fresh(b), Lp)
        @test symv!(similar(b), H, b) == symv!(similar(b), Hp, b)
        E1 = eigen(Symmetric(Float64.(H)), Symmetric(Float64.(S))).values[1]; σ = BigFloat(E1 - 1e-3)
        @test lowest_eig_si(H, S, σ)[1] == lowest_eig_si(Hp, Sp, σ)[1]
        io = IOBuffer(); serialize(io, Sp); seekstart(io); Sq = deserialize(io)
        @test Sq == Sp
        Sq[2, 1] = 5; @test Sp[2, 1] == S[2, 1] && Sq[1, 2] == 5
        Sc = copy(Sp); D = diagonal_scale!(fresh(Hp), Sc)
        @test Sc[5, 3] == D[5] * S[5, 3] * D[3]
    end
    setprecision(BigFloat, 576) do                                # sign and exponent word: special values, aliasing
        @test sympacked_elbytes(576) == 80 && sympacked_elbytes(320) == 48
        P = SymPacked(4)
        @test all(iszero(P[i, j]) && !signbit(P[i, j]) for j in 1:4 for i in j:4)
        for v in (BigFloat(-0.0), BigFloat(NaN), BigFloat(Inf), BigFloat(-Inf), BigFloat(1) / 3, -BigFloat(2)^-100000, BigFloat(7)^5000)
            P[2, 1] = v; w = P[2, 1]
            @test isequal(w, v) && signbit(w) == signbit(v)
        end
        a = BigFloat(5) / 7; y = BigFloat(3) / 11
        P[2, 2] = a; x = HP._el(P, 2, 2)
        z = copy(a); mpfr_fma!(z, z, y, z)
        mpfr_fma!(x, x, y, x); @test P[2, 2] == z
        mpfr_div!(x, x, x); @test P[2, 2] == 1
        @test_throws OverflowError (P[3, 3] = BigFloat(2)^(big(2)^61 + 5))
    end
end

@testset "PackedMatrix and allocation-free MPFR operations" begin
    setprecision(BigFloat, 320) do
        A = PackedMatrix(5, 3)
        @test size(A) == (5, 3) && A[4, 2] == 0
        for j in 1:3, i in 1:5; A[i, j] = BigFloat(i) / (j + 6); end
        B = copy(A); B[1, 1] = 7
        @test A[1, 1] == BigFloat(1) / 7 && B[1, 1] == 7 && B[5, 3] == A[5, 3]
        x = BigFloat(3) / 11; z = BigFloat(); w = BigFloat()
        g() = GC.@preserve A x z begin
            pz = mpfr_ptr(z)
            for j in 1:3, i in 1:5; mpfr_mul!(pz, HP._el(A, i, j), mpfr_ptr(x)); end
        end
        g(); @test @allocated(g()) == 0
        @test z == A[5, 3] * x
        y = BigFloat(5) / 11
        f() = (for _ in 1:100; mpfr_mul!(z, x, y); mpfr_add!(z, z, x); mpfr_powi!(z, x, 13, w); end)
        f(); @test @allocated(f()) == 0
        mpfr_powi!(z, x, 23, w); @test abs(z - x^23) <= 30eps(BigFloat) * x^23
    end
end

@testset "release_task_refs" begin
    function grab()
        X = zeros(UInt8, 200_000_000)
        Threads.@threads :static for t in 1:Threads.nthreads(); X[t] = 1; end
        nothing
    end
    GC.gc(); GC.gc(); before = Base.gc_live_bytes()
    grab(); release_task_refs(); GC.gc(); GC.gc()
    @test Base.gc_live_bytes() - before < 100_000_000
end

@testset "SymPacked on disk (spill!, SymPacked(M; dir))" begin
    setprecision(BigFloat, 320) do
        M = 120
        A = BigFloat[1 / (i + j - 1) + (i == j ? 1 : 0) for i in 1:M, j in 1:M]
        P = SymPacked(A); Q = spill!(copy(P), tempdir())
        @test !spilled(P) && spilled(Q) && !spilled(copy(Q))
        @test all(P[i, j] == Q[i, j] for j in 1:M for i in j:M)
        x = BigFloat[sin(k) for k in 1:M]
        @test symv!(similar(x), P, x) == symv!(similar(x), Q, x)
        L1 = copy(P); chol_lower_ozaki!(L1); release_pages!(Q); chol_lower_ozaki!(Q)
        @test all(L1[i, j] == Q[i, j] for j in 1:M for i in j:M)
        R = SymPacked(M; dir=tempdir()); @test spilled(R) && iszero(R[3, 2])
        copyto!(R, P); release_pages!(R); @test all(R[i, j] == P[i, j] for j in 1:M for i in j:M)
        E = SymPacked(M; precision=320); copyto!(E, R); @test all(E[i, j] == P[i, j] for j in 1:M for i in j:M)
        io = IOBuffer(); serialize(io, R); seekstart(io); Rs = deserialize(io)
        @test !spilled(Rs) && Rs.buf == P.buf
        Sm = SymPacked(Matrix{BigFloat}(I, M, M))
        E0 = lowest_eig_si(P, Sm, big"0.5")[1]
        @test E0 == lowest_eig_si(spill!(copy(P), tempdir()), spill!(copy(Sm), tempdir()), big"0.5")[1]
        @test E0 == lowest_eig_si(spill!(copy(P), tempdir(); evict=true), spill!(copy(Sm), tempdir(); evict=true), big"0.5")[1]
        Qe = spill!(copy(P), tempdir(); evict=true)
        @test Qe.evict && symv!(similar(x), P, x) == symv!(similar(x), Qe, x) == symv!(similar(x), Qe, x)
    end
    setprecision(BigFloat, 576) do                                # reading storage with whole MPFR structs per element
        M = 9; A = SymPacked(M)
        for j in 1:M, i in j:M; A[i, j] = (i + j) % 3 == 0 ? BigFloat(0) : BigFloat(sin(i - 2j)) / (i + j); end
        nl = A.stride - 1; old = zeros(UInt64, (4 + nl) * (M * (M + 1) ÷ 2))
        GC.@preserve old for k in 0:M*(M+1)÷2-1
            po = pointer(old) + 8 * (4 + nl) * k; s, ex = HP._dec(A.buf[A.stride*k+1])
            unsafe_store!(Ptr{Clong}(po), 576); unsafe_store!(Ptr{Cint}(po + 8), s); unsafe_store!(Ptr{Clong}(po + 16), ex)
            unsafe_store!(Ptr{Ptr{UInt64}}(po + 24), Ptr{UInt64}(po + 32))
            for l in 1:nl; unsafe_store!(Ptr{UInt64}(po + 32), A.buf[A.stride*k+1+l], l); end
        end
        io = IOBuffer(); serialize(io, SymPacked(M, 576, 4 + nl, old)); seekstart(io); B = deserialize(io)
        @test B.stride == A.stride && B.buf == A.buf
    end
end

@testset "read-ahead of matrices on disk" begin
    setprecision(BigFloat, 320) do
        M = 300
        H = SymPacked(M; precision=320); S = SymPacked(M; precision=320)
        for j in 1:M, i in j:M
            H[i, j] = BigFloat(cos(i + 2j)) / M + (i == j ? i : 0)
            S[i, j] = BigFloat(sin(i + 3j)) / M + (i == j ? 2 : 0)
        end
        L = copy(S); @test chol_lower_ozaki!(L)
        x = BigFloat[sin(k) for k in 1:M]
        old = HP._PF_BYTES[]
        try
            for bytes in (old, 8 * 1024)                          # one block, and dozens of blocks
                HP._PF_BYTES[] = bytes
                He = spill!(copy(H), tempdir(); evict=true); Se = spill!(copy(S), tempdir(); evict=true)
                Le = spill!(copy(L), tempdir(); evict=true)
                @test symv!(similar(x), Se, x) == symv!(similar(x), S, x)
                @test llt_solve!(fresh(x), Le) == llt_solve!(fresh(x), L)
                @test lt_solve!(fresh(x), Le) == lt_solve!(fresh(x), L)
                σ = big"-0.25"
                A = shifted_lower!(SymPacked(M; precision=320), H, S, σ)
                Ae = spill!(copy(L), tempdir(); evict=true)      # old contents are discarded and overwritten
                shifted_lower!(Ae, He, Se, σ)
                @test all(A[i, j] == Ae[i, j] for j in 1:M for i in j:M)
                evict!(Ae); @test all(A[i, j] == Ae[i, j] for j in 1:M for i in j:M)
            end
        finally
            HP._PF_BYTES[] = old
        end
    end
end

@testset "out-of-core Cholesky" begin
    setprecision(BigFloat, 320) do
        M = 600; nb = 64
        A = SymPacked(M; precision=320)
        for j in 1:M, i in j:M; A[i, j] = i == j ? BigFloat(2) + sin(BigFloat(i)) / 3 : BigFloat(sin(i + 3j)) / M; end
        L1 = copy(A); @test chol_lower_ozaki!(L1; nb=nb)
        elb = 8A.stride
        # budgets: smallest wide panels (nb columns), a few panels, everything; M is not a multiple of nb
        for (budget, evict, private) in ((1.0, :cache, true), (8 * M * nb * elb, :rss, true), (8 * M * nb * elb, :cache, true),
                                         (1e12, :cache, true), (1.0, :cache, false), (8 * M * nb * elb, :rss, false))
            D = spill!(copy(A), tempdir()); evict!(D)
            @test chol_lower_ozaki_ooc!(D; budget=budget, nb=nb, evict=evict, private=private)
            @test all(L1[i, j] == D[i, j] for j in 1:M for i in j:M)
        end
        R = copy(A); @test chol_lower_ozaki_ooc!(R; budget=8 * M * nb * elb, nb=nb)   # a matrix in RAM
        @test all(L1[i, j] == R[i, j] for j in 1:M for i in j:M)
        B = copy(A); B[400, 400] = -1                                               # not positive definite
        @test !chol_lower_ozaki!(copy(B); nb=nb)
        Bs = spill!(copy(B), tempdir()); @test !chol_lower_ozaki_ooc!(Bs; budget=8 * M * nb * elb, nb=nb)
        Bs[1, 1] = BigFloat(7); evict!(Bs); @test Bs[1, 1] == 7                     # the mapping is shared again
    end
end

@testset "page cache of matrices on disk (evict!, evict = :cache)" begin
    # residency in the page cache (mincore), not time. Linux is unchanged by the macOS fix and its tempdir() may be
    # a tmpfs (nothing is ever dropped there), so the residency is checked on macOS only; the values everywhere.
    setprecision(BigFloat, 320) do
        M = 600; nb = 64
        A = SymPacked(M; precision=320)
        for j in 1:M, i in j:M; A[i, j] = i == j ? BigFloat(2) + sin(BigFloat(i)) / 3 : BigFloat(sin(i + 3j)) / M; end
        L1 = copy(A); @test chol_lower_ozaki!(L1; nb=nb)
        res(P) = HP._resident_fraction(P.buf)
        D = spill!(copy(A), tempdir())                        # written through the mapping: cached and dirty
        @test res(D) > 0.9
        evict!(D)
        Sys.isapple() && @test res(D) < 0.05                  # written back and dropped
        @test all(A[i, j] == D[i, j] for j in 1:M for i in j:M)                    # read back from the file
        evict!(D)
        @test chol_lower_ozaki_ooc!(D; budget=8 * M * nb * 8D.stride, nb=nb, evict=:cache)
        Sys.isapple() && @test res(D) < 0.05                  # every panel dropped after use
        @test all(L1[i, j] == D[i, j] for j in 1:M for i in j:M)
        evict!(D); HP._read_cols!(Vector{UInt8}(undef, 1 << 20), D, 1, M, 1)
        @test res(D) > 0.9                                    # pread fills the page cache
        HP._drop_cols!(D, 1, M ÷ 2, :cache)                   # columns 1:300 hold 3/4 of the lower triangle
        Sys.isapple() && @test 0.15 < res(D) < 0.35
        D[M, 1] = BigFloat(5); D[M ÷ 2, M ÷ 2] = BigFloat(6)  # dirty pages are written before they are dropped
        HP._sync_cols!(D, 1, M ÷ 2); HP._drop_cols!(D, 1, M ÷ 2, :cache)
        Sys.isapple() && @test res(D) < 0.35
        @test D[M, 1] == 5 && D[M ÷ 2, M ÷ 2] == 6
        evict!(D); @test D[M, 1] == 5 && D[M ÷ 2, M ÷ 2] == 6
    end
end

"L without WideFloats digits, as for sizes they do not cover and for restarts. There the IFMA and dgemm paths round alike."
