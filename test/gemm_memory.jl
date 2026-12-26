# Memory of the SME Ozaki products (`gemm_ozaki!`, `A * B`): besides A, B and C they need the packed residues of A and of
# B's column blocks and the Int64 sums G (`_sme_bytes`), kept within a fraction of the machine's memory (`_SME_MEMFRAC`)
# by blocks of rows of A whose results are the same bits as one block (`_gemm_ozaki_sme!`).

@testset "SME product memory (blocks of rows of A)" begin
    MR = HP._SME_MR
    # the model: the sizes that `_gemm_ozaki_sme_rows!` allocates (measured as the peak RSS growth of one A * B, Apple M6,
    # 2026-12-12: Float64x2 M = 2000 / 4000 / 8000 0.40 / 1.07 / 3.23 GB, Float64x4 0.71 / 1.89 / 5.05 GB)
    @test isapprox(HP._sme_bytes(2000, 2000, 2000, 17, 256), 0.400e9; rtol=0.01)
    @test isapprox(HP._sme_bytes(8000, 8000, 8000, 17, 256), 3.220e9; rtol=0.01)
    @test isapprox(HP._sme_bytes(4000, 4000, 4000, 30, 256), 1.882e9; rtol=0.01)
    @test isapprox(HP._sme_bytes(8000, 8000, 8000, 31, 256), 5.039e9; rtol=0.01)
    # rows per block: all rows within the budget, else equal blocks of whole panels that fit (down to one panel)
    f = HP._SME_MEMFRAC[]
    try
        HP._SME_MEMFRAC[] = 4.3e9 / Sys.total_memory()             # (an eighth of 32 GiB, whatever the machine)
        @test first(HP._sme_blocks(4000, 4000, 4000, 30, 256)) == 4000
        @test first(HP._sme_blocks(8000, 8000, 8000, 17, 256)) == 8000
        h = first(HP._sme_blocks(12000, 12000, 12000, 31, 256))     # Float64x4 M = 12000: 10.0 GB in one block
        @test h == 3008 && cld(12000, h) == 4 && HP._sme_bytes(h, 12000, 12000, 31, 256) <= HP._sme_mem_budget()
        @test HP._sme_bytes(first(HP._sme_blocks(16000, 16000, 16000, 18, 256)), 16000, 16000, 18, 256) <= 4.3e9
        for (M, N, K) in ((5000, 300, 7000), (700, 9000, 9000), (20000, 64, 3000))
            h = first(HP._sme_blocks(M, N, K, 31, 256))
            @test h == M || (h % MR == 0 && HP._sme_bytes(h, N, K, 31, 256) <= HP._sme_mem_budget())
        end
        # long inner products: B's residues alone over the budget with 256 columns per block, so narrower blocks
        HP._SME_MEMFRAC[] = (HP._sme_bytes(32, 1100, 3000, 17, 128) + 64) / Sys.total_memory()      # + 64: the division rounds
        @test HP._sme_blocks(100, 1100, 3000, 17, 256) == (32, 128)
        @test HP._sme_blocks(100, 1100, 3000, 17, 64) == (100, 64)      # (64 columns: all rows fit)
        HP._SME_MEMFRAC[] = 1e-12
        @test HP._sme_blocks(1000, 1000, 1000, 17, 256) == (MR, 64)      # nothing fits: one panel, 64 columns
        @test HP._sme_blocks(20, 1000, 1000, 17, 256) == (20, 64)        # one panel: no blocks of rows
        HP._SME_MEMFRAC[] = 0.125
        @test HP._sme_blocks(20, 1000, 1000, 17, 256) == (20, 256)
    finally
        HP._SME_MEMFRAC[] = f
    end
    if has_sme()
        # blocks of rows give the same bits as one block: shapes not multiples of the panels (32 rows, 16 columns), the
        # three-buffer pipeline (M ≥ 1536), both signs, inputs with fewer bits (raised scales), BigFloat
        Random.seed!(81)
        for (U, M, K, N) in ((Float64x2, 1601, 333, 405), (Float64x3, 150, 517, 95), (Float64x4, 301, 129, 77), (BigFloat, 70, 90, 50))
            setprecision(BigFloat, 212) do
                A = U.(rand(BigFloat, M, K) .- 0.5); B = U.(rand(BigFloat, K, N) .- 0.5); C0 = U.(rand(BigFloat, M, N) .- 0.5)
                Ai = U.(rand(-9:9, M, K))                                  # exact small integers: fewer input bits
                for (X, Y) in ((A, B), (Ai, B))
                    ref = (gemm_ozaki!(deepcopy(C0), X, Y; backend=:sme), gemm_ozaki!(deepcopy(C0), X, Y; backend=:sme, sub=true))
                    for frac in (1e-12, HP._sme_bytes(max(MR, M ÷ 3), N, K, 31, 256) / Sys.total_memory())
                        try
                            HP._SME_MEMFRAC[] = frac
                            @test gemm_ozaki!(deepcopy(C0), X, Y; backend=:sme) == ref[1]
                            @test gemm_ozaki!(deepcopy(C0), X, Y; backend=:sme, sub=true) == ref[2]
                        finally
                            HP._SME_MEMFRAC[] = f
                        end
                    end
                end
            end
        end
        # narrower blocks of B (long inner product) give the same bits too
        let A = Float64x2.(rand(BigFloat, 100, 3000) .- 0.5), B = Float64x2.(rand(BigFloat, 3000, 1100) .- 0.5),
            C0 = Float64x2.(randn(100, 1100)), ref = gemm_ozaki!(deepcopy(C0), A, B; backend=:sme)
            try
                HP._SME_MEMFRAC[] = (HP._sme_bytes(32, 1100, 3000, 17, 128) + 64) / Sys.total_memory()
                nm = length(HP._crt_offsets(HP._input_bits(A, B, HP._nbits(C0), 3000), 3000; pbits=16)[1].p)
                @test nm == 17 && HP._sme_blocks(100, 1100, 3000, nm, 256) == (32, 128)
                @test gemm_ozaki!(deepcopy(C0), A, B; backend=:sme) == ref
            finally
                HP._SME_MEMFRAC[] = f
            end
        end
        # `A * B` takes the same path
        let A = Float64x2.(randn(200, 150)), B = Float64x2.(randn(150, 90)), ref = A * B
            try
                HP._SME_MEMFRAC[] = 1e-12
                @test A * B == ref
            finally
                HP._SME_MEMFRAC[] = f
            end
        end
    end
end
