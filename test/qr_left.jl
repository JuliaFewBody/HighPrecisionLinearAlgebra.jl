# Left-looking Householder QR whose products keep residues, with SME int16 products (`qr_ozaki!(A; method=:left)`,
# src/factor/qr_left_sme.jl): the same layout as the blocked `qr_ozaki!` (R, V, the diagonal blocks of T), errors as
# small as the blocked path's. Without SME (other CPUs, HPLA_SME=0) only the fallback to the blocked path is checked.

@testset "left-looking residue QR (SME products)" begin
    maxabs(X) = maximum(x -> abs(Float64(x)), X; init=0.0)
    ueps(A) = Float64(eps(eltype(A)))             # BigFloat: at the current precision
    rfac(F) = (k = min(size(F)...); [i <= j ? F[i, j] : zero(F[1, 1]) for i in 1:k, j in 1:size(F, 2)])
    # errors of a QR result: ‖A − QR‖/‖A‖, ‖QᵀQ − I‖, and the largest error of a column (row) relative to that column (row)
    function errs(A, F, Tm)
        Q = qr_Q(F, Tm); E = Q * rfac(F) - A
        col = maximum(fro(E[:, j]) / fro(A[:, j]) for j in axes(A, 2))
        row = maximum(fro(E[i, :]) / fro(A[i, :]) for i in axes(A, 1))
        fro(E) / fro(A), fro(Q' * Q - I), col, row
    end
    blocked(A) = (F = fresh(A); Tm = qr_ozaki!(F; method=:blocked); (F, Tm))
    left(A, nb) = (F = fresh(A); Tm = qr_ozaki!(F; method=:left, nb); (F, Tm))
    @test_throws ArgumentError qr_ozaki!(Float64x2.(randn(4, 4)); method=:other)
    if !has_sme()
        A = Float64x2.(randn(100, 80))
        F1, T1 = blocked(A); F2, T2 = left(A, 0)
        @test F1 == F2 && T1 == T2
    else
        Random.seed!(7)
        for (U, prec) in ((Float64x2, 0), (Float64x4, 0), (BigFloat, 212), (BigFloat, 512))
            setprecision(BigFloat, prec > 0 ? prec : precision(BigFloat)) do
                u = ueps(Matrix{U}(undef, 0, 0))
                for (m, n, nb) in (U === BigFloat ? ((140, 100, 40),) : U === Float64x4 ? ((257, 130, 24),) :
                                  ((240, 240, 64), (257, 130, 24), (200, 120, 0)))
                    A = U.(randn(m, n))
                    F1, T1 = blocked(A); F2, T2 = left(A, nb)
                    @test size(T2) == (nb > 0 ? nb : HP._QR_NB, n)
                    e1 = errs(A, F1, T1); e2 = errs(A, F2, T2)
                    @test e2[1] <= 8 * u * sqrt(m) && e2[2] <= 8 * u * m
                    @test e2[1] <= 2 * e1[1] + 4u && e2[2] <= 2 * e1[2] + 4u
                    @test maxabs(rfac(F1) - rfac(F2)) <= 64 * u * m * maxabs(A)     # the same R (same signs)
                    B = U.(randn(m, 3)); C = qr_mulQ!(qr_mulQ!(fresh(B), F2, T2; trans=true), F2, T2)
                    @test maxabs(C - B) <= 64 * u * m * maxabs(B)
                end
                # columns and rows graded over 2^±20: columnwise errors as on the blocked path; the rows (V and the
                # columns of A have one scale each: normwise) within the blocked path's rowwise error times a small factor
                (U === Float64x4 || prec > 212) && return                     # (graded: Float64x2 and BigFloat 212 bits)
                m, n = U === BigFloat ? (100, 80) : (200, 160); A0 = U.(randn(m, n))
                for (D, what) in ((A0 .* U.(2.0 .^ range(-20, 20; length=n))', :cols), (A0 .* U.(2.0 .^ range(-20, 20; length=m)), :rows))
                    F1, T1 = blocked(D); F2, T2 = left(D, 32)
                    e1 = errs(D, F1, T1); e2 = errs(D, F2, T2)
                    @test e2[1] <= 2 * e1[1] + 8u && e2[2] <= 2 * e1[2] + 8u
                    @test e2[3] <= 4 * e1[3] + 64u * m
                    what === :rows && @test e2[4] <= 64 * e1[4] + 64u * m
                end
            end
        end
        # panels of 64 columns in sub-panels of 16 with SME products between them (`_qr_panel!`: Float64x4, BigFloat),
        # random and graded over 2^±20
        @test HP._qr_sw(Float64x4, 64) == 16 && HP._qr_sw(Float64x2, 64) == 64 && HP._qr_sw(BigFloat, 40) == 16
        for (D, what) in ((Float64x4.(randn(300, 220)), :rand),
                          (Float64x4.(randn(200, 160) .* 2.0 .^ range(-20, 20; length=160)'), :cols),
                          (Float64x4.(randn(200, 160) .* 2.0 .^ range(-20, 20; length=200)), :rows))
            u = ueps(D); m = size(D, 1)
            F1, T1 = blocked(D); F2, T2 = left(D, 64)
            e1 = errs(D, F1, T1); e2 = errs(D, F2, T2)
            @test e2[1] <= 2 * e1[1] + 8u && e2[2] <= 2 * e1[2] + 8u
            @test e2[3] <= 4 * e1[3] + 64u * m
            what === :rows && @test e2[4] <= 64 * e1[4] + 64u * m
        end
        # fallbacks: one panel (k ≤ nb) and m < n run the blocked path
        A = Float64x2.(randn(50, 50)); F1, T1 = blocked(A); F2, T2 = left(A, 0)
        @test F1 == F2 && T1 == T2
        A = Float64x2.(randn(60, 90)); F1, T1 = blocked(A); F2, T2 = left(A, 32)
        F3 = fresh(A); T3 = qr_ozaki!(F3; nb=32)
        @test F2 == F3 && T2 == T3
        # the phases of `times`
        t = Dict{Symbol,Float64}(); qr_ozaki!(Float64x2.(randn(150, 150)); method=:left, nb=32, times=t)
        @test haskey(t, :panel) && haskey(t, :sme_x) && haskey(t, :sme_z)
        @test haskey(t, :sme_la) && haskey(t, :la_residues)                              # (the lookahead ran: 5 panels)
        @test haskey(t, :bg_wait_rec) == !HP._qr_seq()       # (the parts' reconstructions are tasks; with one thread they run in order)
        @test (haskey(t, :bg_wait_t) && haskey(t, :bg_wait_tprev) && haskey(t, :bg_wait_res)) ==  # (T tasks across steps;
              !(HP._qr_seq() && HP._QR_FUSE[])                                              # none in the fused path)
        # the pages given back to the system (`_qr_release!`: the rows of V and of A's residues no product reads, the rows
        # of XT of finished updates, T by rows and the lookahead's sums at the end) change nothing (22 panels)
        let A = Float64x2.(randn(700, 690)), r = HP._QR_RELN[]
            F1, T1 = left(A, 32)
            F2, T2 = try
                HP._QR_RELN[] = 0; left(A, 32)
            finally
                HP._QR_RELN[] = r
            end
            @test F1 == F2 && T1 == T2
            @test HP._qr_left_bytes(A) < (2 * 700 * 690 + 690^2 + 700 * 690) * 17 * 2 + 2 * 690^2 * 16  # (the estimate before)
        end
        # 2 to 5 panels (the T tasks of the last two steps make only S; A's residues run from step 1 into step 2), and the
        # same result twice (the T task of a step runs on into the next one)
        for n in (64, 90, 128, 160)
            A = Float64x2.(randn(170, n)); u = ueps(A)
            F1, T1 = blocked(A); F2, T2 = left(A, 32); F3, T3 = left(A, 32)
            e1 = errs(A, F1, T1); e2 = errs(A, F2, T2)
            @test F2 == F3 && T2 == T3
            @test e2[1] <= 2 * e1[1] + 4u && e2[2] <= 2 * e1[2] + 4u
            @test maxabs(rfac(F1) - rfac(F2)) <= 64 * u * 170 * maxabs(A)
        end
    end
    # method=:auto (the default): the left path from 256 columns with nb = 0 (bit for bit), otherwise the blocked one
    let A = Float64x2.(randn(300, 260)), B = Float64x2.(randn(200, 160))
        Fa = fresh(A); Ta = qr_ozaki!(Fa); Fl = fresh(A); Tl = qr_ozaki!(Fl; method=:left)
        @test Fa == Fl && Ta == Tl
        Fb = fresh(B); Tb = qr_ozaki!(Fb); Fc = fresh(B); Tc = qr_ozaki!(Fc; method=:blocked)
        @test Fb == Fc && Tb == Tc
        Fn = fresh(A); Tn = qr_ozaki!(Fn; nb=64); Fk = fresh(A); Tk = qr_ozaki!(Fk; method=:blocked, nb=64)
        @test Fn == Fk && Tn == Tk
        # too little memory for the left path: blocked
        f = HighPrecisionLinearAlgebra._QR_LEFT_MEMFRAC[]
        try
            HighPrecisionLinearAlgebra._QR_LEFT_MEMFRAC[] = 0.0
            Fm = fresh(A); Tmm = qr_ozaki!(Fm); Fk2 = fresh(A); Tk2 = qr_ozaki!(Fk2; method=:blocked)
            @test Fm == Fk2 && Tmm == Tk2
        finally
            HighPrecisionLinearAlgebra._QR_LEFT_MEMFRAC[] = f
        end
    end
    # both paths' panels (`_geqrt3!`) and the blocked updates read V and Vᵀ through lazy views (`_QrVr`, `_QrVc`),
    # copied into a reused work vector only for the products on the CPU threads (`_qr_opA`): one QR call allocates a few
    # times the matrix (12–13 times with V and Vᵀ made for every product, before 2026-12-12), with the same bits
    let A = Float64x2.(randn(9, 5)), z = zero(Float64x2), o = one(Float64x2), ws = Float64x2[]
        V = [i > j ? A[i, j] : i == j ? o : z for i in 1:9, j in 1:5]
        @test HP._QrVr(A, z, o) == V && HP._QrVc(A, z, o) == permutedims(V) && HP._QrCols(A) == permutedims(A)
        @test HP._qr_opA(HP._QrVc(A, z, o), ws, 3) == permutedims(V) && length(ws) >= 45   # (a small product: copied)
        @test HP._qr_opA(HP._QrVc(A, z, o), ws, 3) isa Base.ReshapedArray
    end
    # (without SME the products go through the residue paths of the other backends: 13–19 times the matrix on an
    # AVX-512 IFMA CPU with 1–8 threads)
    let A = Float64x2.(randn(400, 400)), lim = has_sme() ? 7 : 24
        for meth in (:blocked, :left)
            qr_ozaki!(fresh(A); method=meth)
            @test minimum(@allocated(qr_ozaki!(fresh(A); method=meth)) - sizeof(A) for _ in 1:2) < lim * sizeof(A)
        end
    end
    # BigFloat: the elements of the factors stay distinct objects (the updates' work arrays are reused, zeroed in place)
    setprecision(BigFloat, 212) do
        for meth in (:blocked, :left), (m, n) in ((150, 120), (90, 130))
            F = BigFloat.(randn(m, n)); Tm = qr_ozaki!(F; method=meth, nb=32)
            @test allunique(vcat(vec(objectid.(F)), vec(objectid.(Tm))))
        end
    end
end

# `qr_mulQ!` joins panels into block reflectors of `_QR_MULQ_JOIN[]` columns (T from the panels' T and VᵀV, `_qr_tjoin`)
# when B has at least `_QR_MULQ_JOIN_COLS[]` columns: the same Q B as panel by panel within rounding, Q orthogonal; with
# the switch off (or fewer columns) the bits of the panel-by-panel path
@testset "qr_mulQ! with joined panels" begin
    maxabs(X) = maximum(x -> abs(Float64(x)), X; init=0.0)
    j0, c0 = HP._QR_MULQ_JOIN[], HP._QR_MULQ_JOIN_COLS[]
    try
        Random.seed!(11)
        for (U, prec) in ((Float64x2, 0), (Float64x4, 0), (BigFloat, 212))
            setprecision(BigFloat, prec > 0 ? prec : precision(BigFloat)) do
                u = Float64(eps(U === BigFloat ? BigFloat(1) : one(U)))
                for (m, n, meth, nb) in ((203, 203, :blocked, 24), (190, 150, :left, 32), (130, 200, :blocked, 16))
                    A = U.(randn(m, n)); F = fresh(A); Tm = qr_ozaki!(F; method=meth, nb)
                    k = min(m, n); nbt = size(Tm, 1)
                    @test k % nbt != 0                                      # (a last panel narrower than nb)
                    # T of the joined panels: Q from the joined reflector equals the product of the panels' Q
                    P = view(F, 1:m, 1:min(3nbt, k)); z, o = HP._zero_one(F)
                    Tj = HP._qr_tjoin(P, Tm, 1, nbt); V = HP._QrVr(P, z, o)
                    Qj = Matrix{U}(I, m, m) - V * UpperTriangular(Tj) * V'
                    HP._QR_MULQ_JOIN[] = 0
                    Qp = qr_mulQ!(Matrix{U}(I, m, m)[:, :], view(F, :, 1:size(P, 2)), Tm[:, 1:size(P, 2)])
                    @test maxabs(Qj - Qp) <= 64 * u * m
                    # the joined T is computed with 64 more bits and rounded once: close to the exact one, and no
                    # farther from it than the T made at the element precision
                    pb = U === BigFloat ? 212 : HP.nbits_of(U)
                    Th = setprecision(BigFloat, pb + 128) do
                        HP._qr_tjoin_at(BigFloat.(P), BigFloat.(Tm), 1, nbt)
                    end
                    HP._QR_TJOIN_WIDE[] = false; Tn = HP._qr_tjoin(P, Tm, 1, nbt); HP._QR_TJOIN_WIDE[] = true
                    ew = maxabs(BigFloat.(Tj) - Th); en = maxabs(BigFloat.(Tn) - Th)
                    @test ew <= 2 * u * maxabs(Th)
                    @test ew <= en
                    # the same with all of S = VᵀV made wide (the default makes only the blocks V₁ᵀ V₂ it reads)
                    HP._QR_TJOIN_SBLK[] = false; Tf = HP._qr_tjoin(P, Tm, 1, nbt); HP._QR_TJOIN_SBLK[] = true
                    @test maxabs(BigFloat.(Tf) - Th) <= 2 * u * maxabs(Th)
                    U === BigFloat && @test all(x -> precision(x) == 212, Tf)
                    U === BigFloat && @test all(x -> precision(x) == 212, Tj)
                    for nc in (1, 5, m), tr in (false, true)
                        B = U.(randn(m, nc))
                        HP._QR_MULQ_JOIN[] = 0; Y0 = qr_mulQ!(fresh(B), F, Tm; trans=tr)
                        HP._QR_MULQ_JOIN[] = 3nbt; HP._QR_MULQ_JOIN_COLS[] = c0
                        Yd = qr_mulQ!(fresh(B), F, Tm; trans=tr)
                        nc < c0 && @test isequal(Yd, Y0)                   # too few columns: panel by panel
                        HP._QR_MULQ_JOIN_COLS[] = 1
                        Y1 = qr_mulQ!(fresh(B), F, Tm; trans=tr)
                        @test maxabs(Y1 - Y0) <= 64 * u * m * maxabs(B)
                        @test maxabs(qr_mulQ!(fresh(Y1), F, Tm; trans=!tr) - B) <= 64 * u * m * maxabs(B)
                        # work arrays made per block and the joined T rounded serially: the same bits
                        HP._QR_MULQ_WREUSE[] = false; HP._QR_TROUND_PAR[] = false
                        @test isequal(qr_mulQ!(fresh(B), F, Tm; trans=tr), Y1)
                        HP._QR_MULQ_WREUSE[] = true; HP._QR_TROUND_PAR[] = true
                        # the joined T of the blocks made one block at a time (not in parallel): the same bits
                        tp = HP._QR_TJOIN_PAR[]; HP._QR_TJOIN_PAR[] = !tp
                        @test isequal(qr_mulQ!(fresh(B), F, Tm; trans=tr), Y1)
                        HP._QR_TJOIN_PAR[] = tp
                        HP._QR_MULQ_JOIN_COLS[] = c0
                    end
                    HP._QR_MULQ_JOIN[] = 2nbt + 1                           # rounded down to 2 panels
                    Q = qr_Q(F, Tm; thin=false)
                    @test fro(Q' * Q - I) <= 16 * u * m
                    @test maxabs(Q[:, 1:k] * [i <= j ? F[i, j] : zero(U) for i in 1:k, j in 1:n] - A) <= 64 * u * m * maxabs(A)
                end
            end
        end
    finally
        HP._QR_MULQ_JOIN[] = j0; HP._QR_MULQ_JOIN_COLS[] = c0; HP._QR_TJOIN_WIDE[] = true; HP._QR_TJOIN_SBLK[] = true
        HP._QR_MULQ_WREUSE[] = true; HP._QR_TROUND_PAR[] = true; HP._QR_TJOIN_PAR[] = true
    end
end
