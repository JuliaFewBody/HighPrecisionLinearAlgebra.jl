# Threading and memory helpers: splitting work over threads, a barrier, BLAS thread control, and arrays outside
# the GC. Depends on nothing else in the package.

"Working memory that one task keeps between the calls it makes inside `_serial`: a block for `_with_work` and a stack of arrays for `_tmp`."
mutable struct _TaskWork
    w::Vector{Float64}
    stack::Vector{Vector{Float64}}
    used::Int
    owner::Union{Nothing,Task}
end
_TaskWork() = _TaskWork(Float64[], Vector{Float64}[], 0, nothing)
# Inside `_serial(f)` nothing in the package starts tasks: used where many matrices are computed at the same time (batch.jl).
const _SERIAL = Base.ScopedValues.ScopedValue{Union{Nothing,_TaskWork}}(nothing)
_serial(f, work::_TaskWork=_TaskWork()) = (work.owner = current_task(); work.used = 0; Base.ScopedValues.with(f, _SERIAL => work))
"The working memory of this task, nothing outside `_serial` or in a task started inside it."
_own_work() = (t = _SERIAL[]; t !== nothing && t.owner === current_task() ? t : nothing)

"f(), whose arrays from `_tmp` are used again after it."
function _with_tmp(f::F) where {F}
    t = _own_work(); t === nothing && return f()
    u = t.used; r = f(); t.used = u
    r
end
"An array with undefined elements. Inside `_serial` its memory is used again after the enclosing `_with_tmp`, which must not return it."
function _tmp(::Type{T}, dims::Vararg{Int,N}) where {T,N}
    t = isbitstype(T) ? _own_work() : nothing; t === nothing && return Array{T,N}(undef, dims)
    n = cld(prod(dims) * sizeof(T), 8); k = (t.used += 1)
    k > length(t.stack) && push!(t.stack, Float64[])
    length(t.stack[k]) < n && (t.stack[k] = Vector{Float64}(undef, max(n, 64)))
    unsafe_wrap(Array, Ptr{T}(pointer(t.stack[k])), dims)
end
_is_serial() = _SERIAL[] !== nothing
"Threads that a function of the package may use: all, or one inside `_serial`."
_nthreads() = _is_serial() ? 1 : Threads.nthreads()

"""
f(args...; kw...), found when the call is made and hidden from the compiler. A call that the compiler can resolve is compiled with everything
behind it although it may never be made: the paths for other CPUs took most of the compile time of a product. For every way into
1. a large function that is only one of several choices (the backends of the products and factorizations);
2. functions whose types lead to `_mlo` and `_mhi`: LLVM stops with an error at an IFMA instruction the CPU does not have.
"""
_late(f, args...; kw...) = Base.inferencebarrier(f)(args...; kw...)

"""
A as a view with two ranges, if it is a matrix or a block of one (the same elements, not a copy). Otherwise the code behind would be compiled once
for whole matrices, once for blocks of columns, once for blocks of rows, and so on.
"""
_block(A::AbstractMatrix) = A
_block(A::Matrix) = view(A, 1:size(A, 1), 1:size(A, 2))
_block(A::SubArray{T,2,Matrix{T},<:Tuple{AbstractUnitRange{Int},AbstractUnitRange{Int}}}) where {T} = view(parent(A), map(r -> UnitRange{Int}(r), parentindices(A))...)
_block(A::Transpose{<:Real}) = transpose(_block(parent(A)))
_block(A::Adjoint{<:Real}) = transpose(_block(parent(A)))

"LinearAlgebra's own method of f, for the argument types Ts, where this package has one for its types."
_generic(f, Ts, args...; kw...) = _late(_invoke, f, Ts, values(kw), args...)
@generated _invoke(f, ::Type{Ts}, kw::NamedTuple, args...) where {Ts} = :(invoke(f, $Ts, args...; kw...))      # (Ts as a constant: else 0.7 ms for each call)

"""
`Threads.@spawn` inside `@sync`, which runs the expression at once inside `_serial`. The task itself is not returned. As in a task, the compiler does
not look into the expression from outside (see `_late`).
"""
macro _spawn(ex)
    f = gensym(:f)
    esc(:(let $f = () -> $ex; $_is_serial() ? Base.inferencebarrier($f)() : Threads.@spawn $f(); nothing; end))
end

"`Threads.@threads` on ranges of the iterations, which is a plain loop inside `_serial`."
macro _threads(loop)
    loop isa Expr && loop.head === :for && loop.args[1].head === :(=) || throw(ArgumentError("@_threads needs a loop over one range"))
    i, r = loop.args[1].args
    :(_threaded_loop($(esc(Expr(:->, :sub, Expr(:block, Expr(:for, Expr(:(=), i, :sub), loop.args[2]), nothing)))), $(esc(r))))
end
function _threaded_loop(f::F, r) where {F}
    n = min(_nthreads(), length(r))
    n <= 1 && return (isempty(r) || Base.inferencebarrier(f)(r); nothing)
    @sync for c in Iterators.partition(r, cld(length(r), n)); Threads.@spawn f(c); end
    nothing
end

const _MIN_WORK = 10_000        # below this many element operations, run serially

"""
Split the lower-triangular columns 1:M (column j costs ∝ M − j + 1) into 4·nthreads contiguous blocks of equal work
and call f(block) in parallel. Splitting the columns by count gives the first thread about twice its share.
"""
function _foreach_tri_cols(f, M::Int)
    nt = _nthreads()
    (nt == 1 || M < 2nt) && return (M >= 1 && f(1:M); nothing)
    nb = 4nt; next = Threads.Atomic{Int}(1)
    @sync for _ in 1:nt
        @_spawn while (b = Threads.atomic_add!(next, 1)) <= nb
            c1, c2 = _wsplit(1, M, M, nb, b)
            c2 >= c1 && f(c1:c2)
        end
    end
    nothing
end

"""
Split r into nthreads chunks and call f(chunk) in parallel. With `_CHUNK_HELP[]` the calling task takes chunks itself
(an atomic counter) and then spins only for the chunks other threads started: it does not wait for helper tasks that no
thread has started (all busy with other tasks) and runs no other task meanwhile (a `wait` may pick a long one). The
chunks are the same either way, so the results are too.
"""
function _foreach_chunk(f, r::AbstractUnitRange)
    n = min(_nthreads(), length(r))
    _CHUNK_HELP[] || _CHUNK_SCOPE[] || return @sync for c in Iterators.partition(r, cld(length(r), n))
        @_spawn f(c)
    end
    cs = collect(Iterators.partition(r, cld(length(r), n)))
    _help_first(c -> f(cs[c]), length(cs))
end

const _HELP_FIRST = Ref(true)  # false: a team meets at a barrier (`_team_phases`; tests and A/B)
# Off: 2026-12-12 22:13 (M6, 4 threads, load 15) the panels of `qr!` x2 and x4 M = 2000 took 1.5 and 1.26 times less
# in `_geqrt3!` with it, but the whole `qr!` 0.77 and 0.91 times as fast (the caller spins instead of running other tasks)
const _CHUNK_HELP = Ref(false)
# true: `_foreach_chunk` as with `_CHUNK_HELP[]` in this scope only (the panels of `method=:left`, `_PANEL_HELP[]`)
const _CHUNK_SCOPE = Base.ScopedValues.ScopedValue(false)
# How `_help_first`'s caller waits for chunks still running elsewhere: 0 spin, 1 `yield` (the thread may run other
# tasks), 2 spin 1024 pauses, then sleep 20 µs at a time (the core is free for other threads; `_PANEL_HELP`).
# 2026-12-12 23:05 (M6, quiet, 4 threads): BigFloat 512 `qr!` (its team) M = 1000 / 2000 0.970 / 0.977 the time with 2 than 0
const _HELP_WAIT = Ref(2)

"""
Run g(c) for c ∈ 1:nc: the calling task and nc − 1 helper tasks take c from an atomic counter; the caller returns once
every c is done (spinning for those still running elsewhere). A helper that starts after the last c was taken returns.
The first error is rethrown.
"""
function _help_first(g, nc::Int)
    nc <= 1 && (nc == 1 && g(1); return nothing)
    next = Threads.Atomic{Int}(1); done = Threads.Atomic{Int}(0); err = Threads.Atomic{Int}(0); errs = Vector{Any}(undef, 1)
    function take()
        while (c = Threads.atomic_add!(next, 1)) <= nc
            try
                g(c)
            catch e
                Threads.atomic_cas!(err, 0, 1) == 0 && (errs[1] = e)
            finally
                Threads.atomic_add!(done, 1)
            end
        end
    end
    for _ in 2:nc; @_spawn take(); end
    take()
    _help_wait(done, nc)
    err[] == 0 || throw(errs[1])
    nothing
end

"Wait until done[] ≥ n (`_HELP_WAIT[]`)."
function _help_wait(done::Threads.Atomic{Int}, n::Int)
    mode = _HELP_WAIT[]; spins = 0
    while done[] < n
        if mode == 1
            yield()
        elseif mode == 2 && (spins += 1) > 1024
            Libc.systemsleep(2e-5); GC.safepoint()
        else
            ccall(:jl_cpu_pause, Cvoid, ()); GC.safepoint()
        end
    end
    nothing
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

"Barrier (spin, yield every spinlimit iterations). The two counters lie on cache lines of their own: arriving tasks do not disturb the waiting ones."
mutable struct _Barrier
    const n::Int
    pad1::NTuple{16,Int}
    @atomic cnt::Int
    pad2::NTuple{16,Int}
    @atomic gen::Int
    pad3::NTuple{16,Int}
    _Barrier(n::Int) = (z = ntuple(_ -> 0, Val(16)); new(n, z, 0, z, 0, z))
end
"Gives up the CPU: with as many threads as CPUs, the one that all wait for may be without one."
_os_yield() = @static Sys.isunix() ? (ccall(:sched_yield, Cint, ()); nothing) : nothing
_bwait(b::_Barrier, spinlimit::Int=4096) = _lu_bwait(() -> nothing, b, spinlimit)
"As `_bwait`, and the last task to arrive runs f() before the others go on."
@inline function _lu_bwait(f, b::_Barrier, spinlimit::Int=4096)
    g = @atomic b.gen
    if (@atomic b.cnt += 1) == b.n
        f()
        @atomic b.cnt = 0
        @atomic b.gen += 1
    else
        spins = 0
        while (@atomic b.gen) == g
            spins += 1
            spins >= spinlimit ? (yield(); _os_yield(); spins = 0) : ccall(:jl_cpu_pause, Cvoid, ())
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

# The residue products run one dgemm per (prime, block) in Julia tasks with one BLAS thread each.
function _with_blas_threads(f, n::Int)
    old = BLAS.get_num_threads()
    (n == old || _is_serial()) && return f()                       # the number is the same for all tasks: `batch_map` sets it once
    BLAS.set_num_threads(n)
    try
        f()
    finally
        BLAS.set_num_threads(old)
    end
end

"Call f on row chunks of r in parallel (serially if the work per row w is small)."
_par_rows(f, r, w) = _nthreads() == 1 || length(r) * w < 2_MIN_WORK ? f(r) : _foreach_chunk(f, r)

_free!(ws) = nothing

"A zero-filled array from calloc (not owned by the GC; release with `_free_array!`)."
function _calloc_array(::Type{T}, dims::Int...) where {T}
    n = prod(dims)
    n == 0 && return zeros(T, dims...)
    p = Libc.calloc(n, sizeof(T))
    p == C_NULL && throw(OutOfMemoryError())
    unsafe_wrap(Array, Ptr{T}(p), dims; own=false)
end

"""
    _with_work(f, n) -> f(w)

f with `n` numbers of working memory w (not cleared). The last block is held by a weak reference and used again by the next call, since
giving memory back and touching it anew takes 10 to 20 % of a factorization on many threads; a full garbage collection
releases it. Blocks over 1/`_WORK_PART` of the machine's memory are released at once. A call within f gets a block of its own.
"""
function _with_work(f::F, n::Int) where {F}
    if 8n > Sys.total_memory() ÷ _WORK_PART[]
        w = _calloc_array(Float64, n)
        try; return f(w); finally; _free_array!(w); end
    end
    t = _own_work()
    if t !== nothing                                            # the block of this task, not shared
        w = length(t.w) >= n ? t.w : Vector{Float64}(undef, n); t.w = Float64[]
        try; return GC.@preserve w f(w); finally; length(w) >= length(t.w) && (t.w = w); end
    end
    old = @lock _WORK_LOCK (x = _WORK[].value; _WORK[] = WeakRef(nothing); x)
    w = old isa Vector{Float64} && length(old) >= n ? old : Vector{Float64}(undef, n)
    try
        return GC.@preserve w f(w)
    finally
        @lock _WORK_LOCK ((x = _WORK[].value) isa Vector{Float64} && length(x) >= length(w) || (_WORK[] = WeakRef(w)))
    end
end
const _WORK_PART = Ref(32)
const _WORK = Ref(WeakRef(nothing))
const _WORK_LOCK = ReentrantLock()

"The next array of a block from `_with_work`: o[] numbers are taken so far. Its size in the block is `_work_size(dims...)`."
function _take!(w::Vector{Float64}, o::Ref{Int}, ::Type{T}, dims::Int...) where {T}
    a = o[]; o[] = a + _work_size(dims...)
    o[] <= length(w) || throw(ArgumentError("working memory: $(o[]) of $(length(w)) numbers"))
    unsafe_wrap(Array, Ptr{T}(pointer(w, a + 1)), dims)
end
_work_size(dims::Int...) = 8cld(prod(dims), 8)

const _MMAPPED = Dict{UInt,Int}()           # address => bytes of the arrays from `_mmap_array` (released with munmap)
const _MMAPPED_LOCK = ReentrantLock()
const _MMAP_N = Threads.Atomic{Int}(0)       # arrays made by `_mmap_array` (tests)

"""
A zero-filled array in its own anonymous mapping (not malloc's memory; release with `_free_array!`), for the arrays
whose pages `_qr_unmap!` maps anew. Doing that to pages of malloc's blocks changed memory malloc manages, a suspect of
a heap corruption seen on macOS. macOS only (`_calloc_array` elsewhere,
where nothing is mapped anew).
"""
function _mmap_array(::Type{T}, dims::Int...) where {T}
    Sys.isapple() || return _calloc_array(T, dims...)
    n = prod(dims) * sizeof(T)
    n == 0 && return zeros(T, dims...)
    p = ccall(:mmap, Ptr{Cvoid}, (Ptr{Cvoid}, Csize_t, Cint, Cint, Cint, Int64), C_NULL, n, 3, 0x1000 | 0x0002, -1, 0)
    p == Ptr{Cvoid}(-1) && throw(OutOfMemoryError())      # PROT_READ|WRITE, MAP_ANON|MAP_PRIVATE (macOS)
    @lock _MMAPPED_LOCK (_MMAPPED[UInt(p)] = n)
    Threads.atomic_add!(_MMAP_N, 1)
    unsafe_wrap(Array, Ptr{T}(p), dims; own=false)
end

"Release an array from `_calloc_array` (free) or `_mmap_array` (munmap)."
function _free_array!(A::Array)
    isempty(A) && return nothing
    p = UInt(pointer(A))
    n = @lock _MMAPPED_LOCK pop!(_MMAPPED, p, 0)
    if n > 0
        ccall(:munmap, Cint, (Ptr{Cvoid}, Csize_t), Ptr{Cvoid}(p), n) == 0 ||
            error("munmap failed: ", Libc.strerror(Libc.errno()))
    else
        Libc.free(Ptr{Cvoid}(p))
    end
    nothing
end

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

"f(), adding its time in seconds to times[key] unless times is nothing."
@inline _timed(f, times::Nothing, key::Symbol) = f()

function _timed(f, times, key::Symbol)
    t0 = time_ns(); v = f()
    times[key] = get(times, key, 0.0) + (time_ns() - t0) / 1e9
    v
end

const _BATCH_ALONE = Ref(512.0^3)

"run_(i) for all i, the largest cost first."
function _batch_run(run_::F, cost::Vector{Float64}) where {F}
    order = sortperm(cost; rev=true); nt = _nthreads(); left = sum(cost; init=0.0); k = 1
    while k <= length(order) && (nt == 1 || (cost[order[k]] >= _BATCH_ALONE[] && cost[order[k]] * nt > left))
        run_(order[k]); left -= cost[order[k]]; k += 1
    end
    k > length(order) && return nothing
    next = Threads.Atomic{Int}(k); failed = Threads.Atomic{Int}(0); err = Ref{Any}(nothing)
    nt = min(nt, length(order) - k + 1); old = @lock _WORK_LOCK (x = _BATCH_WORKS[].value; _BATCH_WORKS[] = WeakRef(nothing); x)
    works = old isa Vector{_TaskWork} ? old : _TaskWork[]
    while length(works) < nt; push!(works, _TaskWork()); end
    _with_blas_threads(1) do
        @sync for t in 1:nt
            Threads.@spawn _serial(works[t]) do
                while failed[] == 0 && (j = Threads.atomic_add!(next, 1)) <= length(order)
                    works[t].used = 0
                    try
                        run_(order[j])
                    catch e
                        Threads.atomic_cas!(failed, 0, 1) == 0 && (err[] = e)
                    end
                end
            end
        end
    end
    @lock _WORK_LOCK (_BATCH_WORKS[] = WeakRef(works))
    failed[] == 0 || throw(err[])
    nothing
end
const _BATCH_WORKS = Ref(WeakRef(nothing))      # the working memory of the last batch, used again by the next one unless it was collected
