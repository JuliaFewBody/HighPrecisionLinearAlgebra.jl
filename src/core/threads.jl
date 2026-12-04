# Threading and memory helpers: splitting work over threads, a barrier, BLAS thread control, and arrays outside
# the GC. Depends on nothing else in the package.

const _MIN_WORK = 10_000        # below this many element operations, run serially

"""
Split the lower-triangular columns 1:M (column j costs ∝ M − j + 1) into 4·nthreads contiguous blocks of equal work
and call f(block) in parallel. Splitting the columns by count gives the first thread about twice its share.
"""
function _foreach_tri_cols(f, M::Int)
    nt = Threads.nthreads()
    (nt == 1 || M < 2nt) && return (M >= 1 && f(1:M); nothing)
    nb = 4nt; next = Threads.Atomic{Int}(1)
    @sync for _ in 1:nt
        Threads.@spawn while (b = Threads.atomic_add!(next, 1)) <= nb
            c1, c2 = _wsplit(1, M, M, nb, b)
            c2 >= c1 && f(c1:c2)
        end
    end
    nothing
end

"Split r into nthreads chunks and call f(chunk) in parallel."
function _foreach_chunk(f, r::AbstractUnitRange)
    n = min(Threads.nthreads(), length(r))
    @sync for c in Iterators.partition(r, cld(length(r), n))
        Threads.@spawn f(c)
    end
end

"The t-th of nt contiguous ranges of lo:hi with equal Σ (M − j + 1)."
@inline function _wsplit(lo::Int, hi::Int, M::Int, nt::Int, t::Int)
    hi < lo && return (1, 0)
    u0 = M - lo + 1; u1 = M - hi + 1
    W = (u0 * (u0 + 1) - u1 * (u1 - 1)) / 2
    a = t == 1 ? lo : _wcut(u0, W, (t - 1) / nt, M) + 1
    b = t == nt ? hi : _wcut(u0, W, t / nt, M)
    (max(a, lo), min(b, hi))
end

@inline function _wcut(u0::Int, W::Float64, f::Float64, M::Int)
    x = max(u0 * (u0 + 1) - 2 * f * W, 0.0)
    round(Int, M - (1 + sqrt(1 + 4x)) / 2 + 1)
end

# ---------------------------------------------------------------------------------------------
# Cholesky with persistent workers: `chol_lower!` forks once per column; this version starts the tasks once and
# synchronizes them with a spinning barrier. The operation order is the same, so the result is bit-identical.
# ---------------------------------------------------------------------------------------------

"Sense-reversing barrier (spin, yield every spinlimit iterations)."
struct _Barrier
    n::Int
    cnt::Threads.Atomic{Int}
    gen::Threads.Atomic{Int}
end

_Barrier(n::Int) = _Barrier(n, Threads.Atomic{Int}(0), Threads.Atomic{Int}(0))

@inline function _bwait(b::_Barrier, spinlimit::Int=4096)
    g = b.gen[]
    if Threads.atomic_add!(b.cnt, 1) == b.n - 1
        b.cnt[] = 0
        Threads.atomic_add!(b.gen, 1)
    else
        spins = 0
        while b.gen[] == g
            spins += 1
            spins >= spinlimit ? (yield(); spins = 0) : ccall(:jl_cpu_pause, Cvoid, ())
        end
    end
    nothing
end

"""
    release_task_refs()

Drop each thread's reference to the last task it ran. Julia keeps that task (and the arrays its closure captured)
alive until the thread runs another task, so large matrices used inside `@threads` are not collected.
"""
release_task_refs() = (Threads.@threads :static for _ in 1:Threads.nthreads(); end; nothing)

# BLAS threads spin between calls and compete with the Julia threads, so use half of them by default.
# The dgemm sums are exact, so the thread count does not change the result.
_oz_blas_threads() = max(1, Threads.nthreads() ÷ 2)

function _with_blas_threads(f, n::Int)
    old = BLAS.get_num_threads()
    n == old && return f()
    BLAS.set_num_threads(n)
    try
        f()
    finally
        BLAS.set_num_threads(old)
    end
end

"Call f on row chunks of r in parallel (serially if the work per row w is small)."
_par_rows(f, r, w) = Threads.nthreads() == 1 || length(r) * w < 2_MIN_WORK ? f(r) : _foreach_chunk(f, r)

_free!(ws) = nothing

"A zero-filled array from calloc (not owned by the GC; release with `_free_array!`)."
function _calloc_array(::Type{T}, dims::Int...) where {T}
    n = prod(dims)
    n == 0 && return zeros(T, dims...)
    p = Libc.calloc(n, sizeof(T))
    p == C_NULL && throw(OutOfMemoryError())
    unsafe_wrap(Array, Ptr{T}(p), dims; own=false)
end

_free_array!(A::Array) = (isempty(A) || Libc.free(pointer(A)); nothing)

"""
Number of row blocks r (1..8, ≥ 64 rows each) for nm × r equal dgemm tasks on nt threads: the smallest r with
efficiency nm·r / (nt·⌈nm·r/nt⌉) ≥ 0.97, else the most efficient.
"""
function _gemm_split(nm::Int, nt::Int, nr::Int)
    rmax = clamp(nr ÷ 64, 1, 8)
    eff(r) = nm * r / (nt * cld(nm * r, nt))
    for r in 1:rmax
        eff(r) >= 0.97 && return r
    end
    argmax(eff, 1:rmax)
end
