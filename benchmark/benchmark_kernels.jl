# Cost of the individual operations on one thread: julia -t 1 --project=. benchmark/benchmark_kernels.jl
# Extended-precision arithmetic, and per element: residues, residue products, reconstruction (internal functions).
using HighPrecisionLinearAlgebra, MultiFloats, LinearAlgebra, Printf
const HP = HighPrecisionLinearAlgebra
BLAS.set_num_threads(1)

function timeit(f::F, n, args...; reps=100) where {F}
    f(args...); best = Inf
    for _ in 1:5
        t0 = time_ns(); for _ in 1:reps; f(args...); end
        best = min(best, (time_ns() - t0) / (reps * n))
    end
    best
end
k_fma(x, y, z) = (@inbounds for i in eachindex(x); mpfr_fma!(z[i], x[i], y[i], z[i]); end)
k_mul(x, y, t) = (@inbounds for i in eachindex(x); mpfr_mul!(t, x[i], y[i]); end)
k_add(x, y, t) = (@inbounds for i in eachindex(x); mpfr_add!(t, x[i], y[i]); end)
k_div(x, q, t) = (@inbounds for i in eachindex(x); mpfr_div!(t, x[i], q); end)
m_fms(a, b, c) = (@inbounds for i in eachindex(a); c[i] -= a[i] * b[i]; end)
m_div(a, q, c) = (@inbounds for i in eachindex(a); c[i] = a[i] / q; end)
line(name, v, unit="ns") = (@printf("KERNEL %-58s %8.1f %s\n", name, v, unit); flush(stdout))

function main()
    N = 2000
    for bits in (256, 320, 500, 640)
        setprecision(BigFloat, bits) do
            x = [rand(BigFloat) for _ in 1:N]; y = [rand(BigFloat) for _ in 1:N]; z = [rand(BigFloat) for _ in 1:N]
            t = BigFloat(0); q = rand(BigFloat) + 1
            line("BigFloat $bits: mpfr_fma! (z ← x·y + z)", timeit(k_fma, N, x, y, z))
            line("BigFloat $bits: mpfr_mul!", timeit(k_mul, N, x, y, t))
            line("BigFloat $bits: mpfr_add!", timeit(k_add, N, x, y, t))
            line("BigFloat $bits: mpfr_div!", timeit(k_div, N, x, q, t))
        end
    end
    a = [Float64x4(rand(BigFloat)) for _ in 1:N]; b = [Float64x4(rand(BigFloat)) for _ in 1:N]; c = [Float64x4(rand(BigFloat)) for _ in 1:N]
    line("Float64x4: c ← c − a·b", timeit(m_fms, N, a, b, c; reps=1000))
    line("Float64x4: c ← a / q", timeit(m_div, N, a, Float64x4(1.37), c; reps=1000))

    K = 4096
    for (name, U, bits) in (("BigFloat 256", BigFloat, 256), ("BigFloat 320", BigFloat, 320), ("BigFloat 500", BigFloat, 500),
                            ("Float64x4", Float64x4, 212))
        setprecision(BigFloat, max(bits, 256)) do
            line("$name: constants of Ozaki scheme II (primes, tables; cached after the first call)",
                 timeit(() -> HP._CrtParams(bits, K), 1; reps=3) / 1e6, "ms")
            # residues for the Float64 dgemm path (primes < 2^23)
            cp = HP._CrtParams(bits, K); nm = length(cp.p)
            A = U.(randn(256, 64)); F = zeros(64, 256, nm); e = zeros(Int, 256); rts = [HP._ResTmp(cp, 64)]
            g = (i, k) -> @inbounds(A[i, k])
            line("$name: residues, dgemm path ($nm primes), per element", timeit(() -> HP._gres!(F, e, g, 1:256, 64, cp, rts), 256 * 64; reps=20))
            # one residue product: per prime, G = FAᵀ FB (K = 4096, 256 × 256)
            FA = rand(-1000.0:1000.0, K, 256); FB = rand(-1000.0:1000.0, K, 256); G = zeros(256, 256)
            tg = timeit(() -> HP._residue_gemm!(G, FA, FB), 1; reps=5)
            line("$name: residue product (dgemm), multiply-adds per second per prime", 256 * 256 * K / tg, "G/s")
            line("$name: residue product (dgemm, $nm primes), per output element and inner index", tg * nm / (256 * 256 * K))
            # reconstruction, dgemm path (64 rows)
            tmp = HP._CrtTmp(cp, bits)
            for r in 1:64, m in 1:nm; tmp.zb[r, m] = rand(0:Int(cp.p[m]) - 1); end
            C = U === BigFloat ? reshape([rand(BigFloat) for _ in 1:64], 64, 1) : reshape([Float64x4(rand(BigFloat)) for _ in 1:64], 64, 1)
            ee = zeros(Int, 64); zb0 = copy(tmp.zb)
            line("$name: reconstruction and subtraction from A, dgemm path, per element", timeit(() -> (tmp.zb .= zb0; HP._crt_sub_block!(C, 0, 1, 64, ee, 0, cp, tmp)), 64; reps=200))
            has_ifma() || return
            ip = HP._IfmaParams(bits, K); ni = length(ip.p)
            it = HP._IfmaTmp(ip, bits)
            Gl = [rand(UInt64) >> 12 for _ in 1:64, _ in 1:1, _ in 1:ni]; Gh = [rand(UInt64) >> 12 for _ in 1:64, _ in 1:1, _ in 1:ni]
            line("$name: reconstruction and subtraction from A, IFMA path ($ni primes), per element", timeit(() -> HP._ifma_sub_block!(C, 0, 1, 64, ee, 0, ip, it, Gl, Gh, 0, 1), 64; reps=200))
            # IFMA kernel: 16 × 6 tile, K terms
            pA = rand(UInt64(0):UInt64(2)^51, 16 * 1024); pB = rand(UInt64(0):UInt64(2)^51, 6 * 1024)
            Gl2 = zeros(UInt64, 16, 6); Gh2 = zeros(UInt64, 16, 6)
            tk = GC.@preserve pA pB Gl2 Gh2 timeit(() -> HP._ifma_k16x6!(pointer(Gl2), pointer(Gh2), 16, pointer(pA), pointer(pB), 1024, false), 1; reps=2000)
            line("$name: residue product (IFMA kernel), multiply-adds per second per prime", 16 * 6 * 1024 / tk, "G/s")
            line("$name: residue product (IFMA, $ni primes), per output element and inner index", tk * ni / (16 * 6 * 1024))
            # IFMA residues of a column block (the left-looking Cholesky stores these)
            bk = (LT = [zeros(UInt64, 16, 16t, ni) for t in 1:4],)  # residue tiles of rows 1:64
            L = U === BigFloat ? [rand(BigFloat) for _ in 1:64, _ in 1:64] : [Float64x4(rand(BigFloat)) for _ in 1:64, _ in 1:64]
            line("$name: residues, IFMA path ($ni primes), per element",
                 timeit(() -> HP._ifma_res_rows!(bk, L, 49, 1:16, fill(1, 16), ip, 1:16, zeros(UInt64, max(ip.n52, 48))), 16 * 16; reps=200))
        end
    end
end
main()
