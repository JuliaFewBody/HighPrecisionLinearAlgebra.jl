# Residue products on Arm SME (Apple M4 and later), int16 residues with exact int64 sums.
#
# The SME unit's 4-way widening outer product SMOPA (FEAT_SME_I16I64) multiplies int16 vectors into int64 tiles: one
# instruction is 8×8×4 multiply-adds (1.1·10^12 per second on an Apple M6, four times its FP64 rate). With primes below
# 2^16 the symmetric residues fit in int16, every product is below 2^30 and the sums are exact for any practical inner
# length, so Ozaki scheme II needs no splitting of the inner dimension and about 16 bits per prime (Float64 dgemm:
# about 21 bits per prime at a quarter of the rate).
#
# The kernel (deps/sme/hpla_sme.c) is compiled with the system clang on first use and cached in the depot's scratch
# space; without clang, SME, or with HPLA_SME=0, the dgemm path is used. The SME work runs on a worker thread of the
# library steered to the performance-core SME unit (the job pool in hpla_sme.c also has one for the much slower
# efficiency-core unit, off by default), started asynchronously so that the Julia threads compute residues and
# reconstruct meanwhile (`_sme_pipeline`).

const _SME_SRC = normpath(joinpath(@__DIR__, "..", "..", "deps", "sme", "hpla_sme.c"))

const _SME_STATE = Ref(0)                         # 0: not checked, 1: available, −1: not available

const _SME_FPTR = Ref(C_NULL)                     # hpla_sme_gemm_i16i64

const _SME_START = Ref(C_NULL)                    # hpla_sme_start (job pool)

const _SME_WAIT = Ref(C_NULL)                     # hpla_sme_wait

const _SME_RUNLOCK = ReentrantLock()              # one batch at a time

const _SME_LOCK = ReentrantLock()

const _SME_ABI = 4

"sysctl integer value by name (0 if absent)."
function _sysctl_int(name::AbstractString)
    r = Ref{Int64}(0); sz = Ref{Csize_t}(8)
    ccall(:sysctlbyname, Cint, (Cstring, Ptr{Int64}, Ptr{Csize_t}, Ptr{Cvoid}, Csize_t), name, r, sz, C_NULL, 0) == 0 || return 0
    sz[] == 4 ? Int(r[] % Int32) : Int(r[])
end

"Whether the CPU has SME2 with int16→int64 outer products (Apple M4 and later)."
_cpu_has_sme() = Sys.isapple() && Sys.ARCH === :aarch64 &&
                 _sysctl_int("hw.optional.arm.FEAT_SME2") == 1 && _sysctl_int("hw.optional.arm.FEAT_SME_I16I64") == 1

function _sme_build_dir()
    d = joinpath(first(DEPOT_PATH), "scratchspaces", "d87fc852-dd95-4f87-831c-e4755d032461", "sme")
    mkpath(d)
    d
end

"Compile (once per source version) and load the SME kernel library; return true on success."
function _sme_load()
    src = read(_SME_SRC)
    lib = joinpath(_sme_build_dir(), "libhpla_sme_" * string(hash(src); base=16) * ".dylib")
    if !isfile(lib)
        cc = Sys.which("clang")
        cc === nothing && return false
        tmp = lib * ".tmp$(getpid())"
        ok = success(pipeline(`$cc -O3 -mcpu=apple-m4 -shared -fPIC -o $tmp $_SME_SRC`; stdout=devnull, stderr=devnull))
        ok || (rm(tmp; force=true); return false)
        mv(tmp, lib; force=true)
    end
    h = Base.Libc.Libdl.dlopen(lib; throw_error=false)
    h === nothing && return false
    ccall(Base.Libc.Libdl.dlsym(h, :hpla_sme_abi_version), Cint, ()) == _SME_ABI || return false
    _SME_FPTR[] = Base.Libc.Libdl.dlsym(h, :hpla_sme_gemm_i16i64)
    _SME_START[] = Base.Libc.Libdl.dlsym(h, :hpla_sme_start)
    _SME_WAIT[] = Base.Libc.Libdl.dlsym(h, :hpla_sme_wait)
    true
end

"""
    has_sme() -> Bool

Whether residue products can run on Arm SME (int16 → int64 outer products; Apple M4 and later). The kernel is compiled
with the system `clang` on first use. The environment variable `HPLA_SME=0` makes it return false.
"""
function has_sme()
    get(ENV, "HPLA_SME", "1") == "0" && return false
    if _SME_STATE[] == 0
        lock(_SME_LOCK) do
            _SME_STATE[] == 0 && (_SME_STATE[] = (_cpu_has_sme() && try _sme_load() catch; false end) ? 1 : -1)
        end
    end
    _SME_STATE[] == 1
end

const _SME_MR = 32          # rows of A per panel
const _SME_NR = 16          # columns of B per panel

const _SME_KC = 32          # inner indices per chunk of residues (a multiple of 4)

"""
Whether the residue products may use 32-bit digits with `cp.pw2`: the sums nw · |digit| · |pw2| < nw · L · 2^32 · 2^15
must stay below 2^53 (L = 1 for MPFR digits, the number of limbs for MultiFloat digit slots).
"""
_wide_pieces(cp::_CrtParams, L::Int) = size(cp.pw2, 1) > 0 && size(cp.pw2, 1) * L <= 62

_digit_limbs(x) = x isa MultiFloat ? length(x._limbs) : 1

"""
Residues of the n vectors x(i, ·) = get(i, k), k ∈ 1:K, (rows of A, or columns of B) for all primes, times `sg` (±1),
packed for the SME kernel in panels of w ∈ (32, 16) vectors: P[m] holds prime m, panel pnl (0-based) at
P[m][(pnl·kg + g)·4w + 32s + 4r + q + 1] = residue of x(8s + r + 1, 4g + q + 1) (zero beyond n and K), kg = ⌈K/4⌉.
e[i] receives the scale of vector i (as in `_gres!`). Only the panels in `panels` (default: all) are computed; they are
distributed over the threads (`_sme_res_panel!`).
"""
# Scratch of `_sme_residues!` kept between calls (2026-12-11 14:00). Allocating and zeroing it in every task of every call
# took 13% of the time of a batch of 200 products of 64³ (Float64x2). Every use overwrites what it reads (one task already
# reused it across panels), so old contents do no harm. At most 4 per thread are kept.
const _SME_RT_POOL = Tuple{NTuple{3,Int},_ResTmp,Vector{Int16}}[]
const _SME_RT_LOCK = Threads.SpinLock()

function _sme_rt_take(cp::_CrtParams, w::Int)
    key = (cp.nin, length(cp.p), w)
    lock(_SME_RT_LOCK)
    try
        for i in length(_SME_RT_POOL):-1:1
            if _SME_RT_POOL[i][1] == key
                _, rt, T16 = _SME_RT_POOL[i]; deleteat!(_SME_RT_POOL, i)
                return rt, T16
            end
        end
    finally
        unlock(_SME_RT_LOCK)
    end
    _ResTmp(cp, w * _SME_KC + 8), Vector{Int16}(undef, w * 4cld(_SME_KC, 4))   # + 8: rows of R not 2^k apart (`_limb_res!`)
end

function _sme_rt_give!(cp::_CrtParams, w::Int, rt::_ResTmp, T16::Vector{Int16})
    lock(_SME_RT_LOCK)
    try
        length(_SME_RT_POOL) >= 4Threads.nthreads() && popfirst!(_SME_RT_POOL)
        push!(_SME_RT_POOL, ((cp.nin, length(cp.p), w), rt, T16))
    finally
        unlock(_SME_RT_LOCK)
    end
    nothing
end

function _sme_residues!(P::Vector{Vector{Int16}}, e::AbstractVector{Int}, get::G, n::Int, K::Int, cp::_CrtParams, w::Int;
                        sg::Float64=1.0, panels::UnitRange{Int}=0:cld(n, w)-1, eoff::Int=0) where {G}
    np = length(panels)
    np == 0 && return P
    x1 = get(1, 1); v = Val(x1 isa MultiFloat); wide = _wide_pieces(cp, _digit_limbs(x1))
    next = Threads.Atomic{Int}(0)
    @sync for _ in 1:min(Threads.nthreads(), np)
        Threads.@spawn begin
            rt, T16 = _sme_rt_take(cp, w)
            while (q = Threads.atomic_add!(next, 1)) < np
                _sme_res_panel!(P, first(panels) + q, e, get, n, K, cp, w, rt, v, sg, wide, eoff, T16)
            end
            _sme_rt_give!(cp, w, rt, T16)
        end
    end
    P
end

"""
One panel of `_sme_residues!`, in chunks of `_SME_KC` inner indices: the 16-bit or (`wide`) 32-bit digits of the chunk
(`_digit_rows!`, with the row scales found first), times 2^{16(q−1)} or 2^{32(q−1)} mod p_m in one dgemm, then the
symmetric residues are written as Int16 straight into the packed panels (each chunk is a contiguous stretch of every
P[m]; the Float64 residues stay in the cache).
"""
function _sme_res_panel!(P::Vector{Vector{Int16}}, pnl::Int, e, get::G, n::Int, K::Int, cp::_CrtParams, w::Int, rt::_ResTmp,
                         v::Val, sg::Float64, wide::Bool, eoff::Int=0,
                         T16::Vector{Int16}=Vector{Int16}(undef, w * 4cld(_SME_KC, 4))) where {G}
    nm = length(cp.p); nin = cp.nin; kg = cld(K, 4); off = pnl * kg * 4w; i0 = pnl * w; nr = min(w, n - i0)
    ep = view(e, i0+1:i0+nr)
    for r in 1:nr                                          # eoff: scales raised for inputs with fewer bits (`_crt_offsets`)
        x = _row_scale(get, i0 + r, K, v); ep[r] = x == typemin(Int) ? x : x + eoff
    end
    pw = wide ? cp.pw2 : cp.pw; nw = size(pw, 1); W = wide ? 2_CRT_PIECE : _CRT_PIECE
    for k0 in 0:_SME_KC:K-1
        kn = min(_SME_KC, K - k0); nn = nr * kn
        PC = view(rt.PC, 1:nn, 1:nw)
        R = view(rt.R, 1:nn, :)
        if v isa Val{true} && _LIMB_RES[]
            _limb_res!(R, rt.sg, ep, (i, k) -> get(i0 + i, k0 + k), nr, kn, cp)
        else
            _digit_rows!(PC, rt.sg, ep, (i, k) -> get(i0 + i, k0 + k), 1:nr, kn, cp.B, nw, rt.pcs, v, true, W)
            BLAS.gemm!('N', 'N', 1.0, PC, pw, 0.0, R)
        end
        @inbounds for t in 1:nn; rt.sg[t] *= sg; end
        g0 = k0 >> 2
        sgv = rt.sg; kn4 = 4cld(kn, 4)                             # groups of 4 inner indices (the last padded with 0)
        # Per prime: (1) the symmetric residues of the chunk into T16, rows padded to kn4 (one long vectorized loop),
        # (2) element (r, 4gl + q + 1) → off + (g0 + gl)·4w + 4(r − 1) + q: 4 Int16 moved as one UInt64. 1.5 times
        # faster than computing each group of 4 in place (docs/worklog/2026-12-11_1028.md).
        @inbounds for m in 1:nm
            Pm = P[m]; pm = cp.p[m]; pi = cp.pinv[m]
            for r in 1:nr
                o = (r - 1) * kn; t = (r - 1) * kn4
                @simd for k in 1:kn
                    T16[t + k] = unsafe_trunc(Int16, sgv[o+k] * _smod16(R[o+k, m], pm, pi))
                end
                for k in kn+1:kn4; T16[t + k] = Int16(0); end
            end
            GC.@preserve Pm T16 begin
                p64 = Ptr{UInt64}(pointer(Pm)); t64 = Ptr{UInt64}(pointer(T16))
                for gl in 0:(kn4 >> 2)-1
                    pos = (off + (g0 + gl) * 4w) >> 2
                    for r in 1:nr
                        unsafe_store!(p64, unsafe_load(t64, ((r - 1) * kn4 + 4gl) >> 2 + 1), pos + r)
                    end
                end
            end
        end
    end
    if nr < w                                                    # vectors beyond n: zero
        @inbounds for m in 1:nm, g in 0:kg-1, r in nr+1:w
            b = off + g * 4w + 4(r - 1) + 1                         # = 32⌊(r−1)/8⌋ + 4((r−1) mod 8)
            for q in 0:3; P[m][b + q] = Int16(0); end
        end
    end
    nothing
end

"""
G[1:32mp, 1:16np] (+)= Aᵀ B for packed panels (kg groups of 4 inner indices): one call of the SME kernel. G is an Int64
column-major array with leading dimension ldg. The caller keeps the arrays alive.
"""
function _sme_gemm!(G::Ptr{Int64}, ldg::Int, A::Ptr{Int16}, astride::Int, B::Ptr{Int16}, bstride::Int,
                    mp::Int, np::Int, kg::Int, acc::Bool)
    ccall(_SME_FPTR[], Cvoid, (Ptr{Int64}, Int64, Ptr{Int16}, Int64, Ptr{Int16}, Int64, Int64, Int64, Int64, Int32),
          G, ldg, A, astride, B, bstride, mp, np, kg, Int32(acc))
end

"Panels of A per kernel call: a block of A of at most about 6 MiB stays in the L2 cache while the panels of B pass."
_sme_mc_panels(kg::Int) = max(1, (6 << 20) ÷ (8kg * _SME_MR))

const _SME_KGMAX = 4096    # groups of 4 inner indices per call in `_sme_residue_gemm!` (longer ones accumulate in G)

"One call of the SME kernel (layout of `hpla_sme_job` in deps/sme/hpla_sme.c)."
struct _SmeJob
    C::Ptr{Int64}; ldc::Int64; A::Ptr{Int16}; astride::Int64; B::Ptr{Int16}; bstride::Int64
    mp::Int64; np::Int64; kg::Int64; accumulate::Int64   # bit 0: add to C; bit 1 (`_SME_HALF`): last B panel half
    S::Ptr{Int64}               # with accumulate: C = S + the product (S in C's layout); null: S = C
end
_SmeJob(C, ldc, A, astride, B, bstride, mp, np, kg, acc) = _SmeJob(C, ldc, A, astride, B, bstride, mp, np, kg, acc, Ptr{Int64}(0))
const _SME_HALF = 2         # accumulate flag: the last B panel has ≤ 8 used columns; only its left 8 are computed and stored

"""
Append to `jobs` the kernel calls for G[1:32mp, 1:16np] = Aᵀ B (packed residues of one prime: A mp panels, B np panels,
kg groups of 4 inner indices), over blocks of A that stay in the L2 cache. Each job covers the whole inner dimension.
"""
function _sme_jobs!(jobs::Vector{_SmeJob}, G::AbstractMatrix{Int64}, PA::Vector{Int16}, PB::Vector{Int16}, mp::Int, np::Int, kg::Int)
    size(G, 1) >= _SME_MR * mp && size(G, 2) >= _SME_NR * np || throw(DimensionMismatch("G too small"))
    _sme_jobs!(jobs, pointer(G), stride(G, 2), pointer(PA), kg * 4_SME_MR, pointer(PB), kg * 4_SME_NR, mp, np, kg)
end

"The same with raw pointers and panel strides (in Int16 elements); the caller checks the sizes."
function _sme_jobs!(jobs::Vector{_SmeJob}, pg::Ptr{Int64}, ldg::Int, pa::Ptr{Int16}, astride::Int, pb::Ptr{Int16}, bstride::Int,
                    mp::Int, np::Int, kg::Int)
    mcp = _sme_mc_panels(kg)
    for i0 in 0:mcp:mp-1
        push!(jobs, _SmeJob(pg + 8 * i0 * _SME_MR, ldg, pa + 2 * i0 * astride, astride, pb, bstride, min(mcp, mp - i0), np, kg, 0))
    end
    jobs
end

"""
Whether to give SME jobs to the efficiency-core unit too (`HPLA_SME_E=1`). Off by default: on an Apple M6 it does
about 0.06·10^12 int16 multiply-adds per second on data from memory, against 1.1·10^12 on the performance-core unit, so
the jobs it takes finish last and slow the batch down (docs/design/machine.md).
"""
_sme_use_e() = get(ENV, "HPLA_SME_E", "0") == "1"

"""
Start SME jobs on the library's worker threads (the performance-core unit, and with `use_e` also the efficiency-core
unit) and return at once; `_sme_wait!` waits. The caller holds `_SME_RUNLOCK` and keeps `jobs` and the arrays they point
to alive until `_sme_wait!` returns.
"""
function _sme_start!(jobs::Vector{_SmeJob}; use_e::Bool=_sme_use_e())
    r = ccall(_SME_START[], Int32, (Ptr{_SmeJob}, Int64, Int32, Int32), jobs, length(jobs), Int32(1), Int32(use_e))
    r == 0 || error("SME worker threads could not be started")
    nothing
end

"Wait (GC-safe) for the SME batch started last; return its duration in seconds."
_sme_wait!() = (fp = _SME_WAIT[]; (@ccall gc_safe=true $fp()::Int64) / 1e9)

"""
Run SME jobs on the library's worker threads and wait (see `_sme_start!`); return the seconds the batch took. The caller
keeps the arrays the jobs point to alive.
"""
function _sme_run!(jobs::Vector{_SmeJob}; use_e::Bool=_sme_use_e())
    isempty(jobs) && return 0.0
    lock(_SME_RUNLOCK) do
        GC.@preserve jobs (_sme_start!(jobs; use_e); _sme_wait!())
    end
end

_qos_get() = (r = Ref{UInt32}(0); ccall(:pthread_get_qos_class_np, Cint, (Ptr{Cvoid}, Ptr{UInt32}, Ptr{Cint}),
                                          ccall(:pthread_self, Ptr{Cvoid}, ()), r, C_NULL); r[])

_qos_set(c::UInt32) = ccall(:pthread_set_qos_class_self_np, Cint, (UInt32, Cint), c, 0)

const _QOS_UTILITY = UInt32(0x11)

"""
Run f() with the Julia threads at quality-of-service class utility (macOS), and restore their classes afterwards. The
SME worker thread is user-interactive: when the Julia threads have the same class (as in a process started from a
terminal) and keep the performance cores busy, it loses its core, and the SME products drop from 1.1·10^12 to
0.2–0.5·10^12 multiply-adds per second (docs/design/machine.md). `HPLA_SME_QOS=0` turns this off. Does nothing when the
threads cannot be visited one by one (`@threads :static` inside other threaded code).
"""
# Calls of `_with_low_qos` that overlap share one lowering: the first saves each thread's QoS and lowers it, the last
# restores it (2026-12-12 review: a later call saved the lowered QoS as the original, and the restoring
# `@threads :static` threw when another task was inside `@threads`, after the product was done).
const _QOS_LOCK = ReentrantLock()
const _QOS_USERS = Ref(0)
const _QOS_OLD = UInt32[]                    # each thread's QoS before the lowering; empty: not lowered

_qos_each!(g) = (Threads.@threads :static for i in 1:Threads.nthreads(); g(i); end; nothing)

"Restore the saved QoS; `@threads :static` fails while another task is inside `@threads`, so retry for up to 1 s."
function _qos_restore!()
    for _ in 1:200
        try
            _qos_each!(i -> (_QOS_OLD[i] == 0 || _qos_set(_QOS_OLD[i])))
            empty!(_QOS_OLD); return true
        catch
            sleep(0.005)
        end
    end
    false                                    # still lowered: the next call restores it at its end
end

"""
Whether `_with_low_qos` lowers the QoS with `nt` Julia threads: `_QOS_LOWER[]` if set (true/false, for tests and
benchmarks), else only when the Julia threads can fill the fast cores, `nt >= _qos_min_threads()` (the cores that are
not efficiency cores, 6 on the machine of the studies: 2 Super + 4 Performance). With fewer threads a fast core
stays free for the SME worker, and lowering only slows the Julia threads, which then decide the time. Lowered / kept, the
same process alternating, min of 3 (docs/design/t1_product.md, 2026-12-12 18:58): 1 thread, `mul!` 1.17–4.36
(Float64x2, Float64x4, BigFloat 212 at M = 1000 and 2000), `lu!` 4.11, `cholesky!` 4.85, `qr!` 1.22 (Float64x2,
M = 1000); 4 threads, `mul!` 0.97–3.10, `lu!` 3.12, `cholesky!` 2.36, `qr!` 2.02.
With 8 threads lowering kept the SME at 1.06·10^12 (docs/design/machine.md) and sped the left factorizations up
(`_sl_low_qos`).
"""
_qos_lowers(nt::Integer=Threads.nthreads()) = something(_QOS_LOWER[], nt >= _qos_min_threads())

const _QOS_LOWER = Ref{Union{Nothing,Bool}}(nothing)
const _QOS_MIN_THREADS = Ref(0)              # 0: `_fast_cores()`

_qos_min_threads() = (m = _QOS_MIN_THREADS[]; m > 0 ? m : _fast_cores())

"Physical cores of all performance levels but the last (the efficiency cores); `Sys.CPU_THREADS` if not known."
function _fast_cores()
    nl = _sysctl_int("hw.nperflevels")
    n = nl >= 2 ? sum(l -> _sysctl_int("hw.perflevel$(l).physicalcpu"), 0:nl-2) : 0
    n > 0 ? n : Sys.CPU_THREADS
end

function _with_low_qos(f)
    (Sys.isapple() && get(ENV, "HPLA_SME_QOS", "1") != "0" && _qos_lowers()) || return f()
    entered = lock(_QOS_LOCK) do
        if _QOS_USERS[] == 0 && isempty(_QOS_OLD)
            old = zeros(UInt32, Threads.nthreads())
            try
                _qos_each!(i -> (old[i] = _qos_get(); _qos_set(_QOS_UTILITY)))
            catch                            # inside another `@threads`: run at the present QoS
                return false
            end
            append!(_QOS_OLD, old)
        end
        _QOS_USERS[] += 1
        true
    end
    entered || return f()
    try
        f()
    finally
        lock(_QOS_LOCK) do
            _QOS_USERS[] -= 1
            _QOS_USERS[] == 0 && !isempty(_QOS_OLD) && _qos_restore!()
        end
    end
end

"""
Pipeline over ns steps: `prep!(s)` on the CPU threads, then `jobs!(s)` returns the SME jobs of step s, which run on the
SME workers while the CPU threads do `post!(s − 1)` and `prep!(s + 1)`; `post!(ns)` last. The steps choose their
buffers so that step s + 1's prep! and step s − 1's post! do not touch what step s's jobs use. The caller keeps the
arrays the jobs point to alive. `times` receives `:residues` (prep!), `:products` (the SME batches), `:reconstruction`
(post!) and `:stall` (the CPU waiting for the SME after its own work); the phases overlap, so they add up to more than
the total time. `work` (multiply-adds of all the SME products) decides whether the CPU threads' QoS is lowered
(`_with_low_qos`, and only with as many Julia threads as fast cores, `_qos_lowers`): it costs about 0.2 ms (waking the lowered threads to restore them), which only pays when the products
take longer than `_SME_QOS_WORK` multiply-adds (about 2 ms).
"""
function _sme_pipeline(prep!::F1, jobs!::F2, post!::F3, ns::Int, times, work::Real=Inf) where {F1,F2,F3}
    ns == 0 && return nothing
    work > _SME_QOS_WORK || return _sme_pipeline_run(prep!, jobs!, post!, ns, times)
    _with_low_qos(() -> _sme_pipeline_run(prep!, jobs!, post!, ns, times))
end

const _SME_QOS_WORK = 2.0e9

function _sme_pipeline_run(prep!::F1, jobs!::F2, post!::F3, ns::Int, times) where {F1,F2,F3}
    _timed(() -> prep!(1), times, :residues)
    lock(_SME_RUNLOCK) do
        for b in 1:ns
            jobs = jobs!(b)
            GC.@preserve jobs begin
                _sme_start!(jobs)
                try
                    b > 1 && _timed(() -> post!(b - 1), times, :reconstruction)
                    b < ns && _timed(() -> prep!(b + 1), times, :residues)
                finally
                    ts = time_ns(); dt = _sme_wait!()
                    if times !== nothing
                        times[:products] = get(times, :products, 0.0) + dt
                        times[:stall] = get(times, :stall, 0.0) + (time_ns() - ts) / 1e9
                    end
                end
            end
        end
    end
    _timed(() -> post!(ns), times, :reconstruction)
    nothing
end

"""
Columns of B per pipeline block: a multiple of 16, at most `wc` (and N), at least 64, small enough for four blocks when
N allows it, and for the Int64 products of one block (M × w × nm) to stay below about 256 MiB.
"""
function _sme_wc(wc::Int, M::Int, N::Int, nm::Int)
    w = max(64, min(wc, cld(N, 4), (256 << 20) ÷ (8 * max(M, 1) * max(nm, 1))))
    min(cld(w, _SME_NR), cld(N, _SME_NR)) * _SME_NR
end

"""
G[1:32mp, 1:16np] = Aᵀ B for the packed residues of one prime (A: mp panels, B: np panels, kg groups of 4 inner indices),
on the calling thread, in calls over blocks of A that stay in the L2 cache (longer inner products accumulate in G).
"""
function _sme_residue_gemm!(G::AbstractMatrix{Int64}, PA::Vector{Int16}, PB::Vector{Int16}, mp::Int, np::Int, kg::Int)
    ldg = stride(G, 2); astride = kg * 4_SME_MR; bstride = kg * 4_SME_NR
    size(G, 1) >= _SME_MR * mp && size(G, 2) >= _SME_NR * np || throw(DimensionMismatch("G too small"))
    mcp = _sme_mc_panels(min(kg, _SME_KGMAX))
    GC.@preserve G PA PB begin
        pg = pointer(G); pa = pointer(PA); pb = pointer(PB)
        for g0 in 0:_SME_KGMAX:kg-1
            gn = min(_SME_KGMAX, kg - g0)
            for i0 in 0:mcp:mp-1
                _sme_gemm!(pg + 8 * i0 * _SME_MR, ldg, pa + 2 * (i0 * astride + g0 * 4_SME_MR), astride,
                           pb + 2 * g0 * 4_SME_NR, bstride, min(mcp, mp - i0), np, gn, g0 > 0)
            end
        end
    end
    G
end

"The residue products `backend=:auto` uses: SME if available, else AVX-512 IFMA, else Float64 dgemm (any CPU)."
_auto_backend() = has_sme() ? :sme : has_ifma() ? :ifma : :blas

"""
    cpu_features() -> NamedTuple

The CPU features this package looks at and the residue-product path that `gemm_ozaki!` (and the products and factorizations
built on it) chooses with `backend=:auto`: `(; sme, ifma, neon, avx2, backend)`. `sme` and `ifma` are `has_sme()` and
`has_ifma()` (the environment variables `HPLA_SME=0` and `HPLA_IFMA=0` turn them off); `neon` and `avx2` are reported only
(the `:blas` path runs on any CPU through the BLAS that Julia uses). `backend` is `:sme`, `:ifma` or `:blas`.
"""
cpu_features() = (; sme=has_sme(), ifma=has_ifma(), neon=Sys.ARCH === :aarch64, avx2=_cpuid_test(:JL_X86_avx2),
                    backend=_auto_backend())
