# Many matrices of any sizes at the same time: one thread for each of them instead of all threads for one after the other.
"""
    batch_map(f, As, Bs...; cost)

`[f(A, B...) for (A, B...) in zip(As, Bs...)]` on all threads, for many small matrices, with any function: `batch_map(lu, As)`, `batch_map(qr, As)`,
`batch_map(\\\\, As, Bs)`, `batch_map(A -> eigen(Symmetric(A)), As)`, …

Each call runs on one thread, and functions of this package use only that thread and keep their working memory for the next matrix. The most expensive ones
come first, by `cost(A)`, the number of operations of a factorization if not given. A matrix that is large and more than one thread's share of all the work is
computed alone, with all threads. `f` must not change data that other calls use.
"""
function batch_map(f::F, As, Bs...; cost::G=_batch_cost) where {F,G}
    n = length(As); all(B -> length(B) == n, Bs) || throw(DimensionMismatch("the lists have different lengths"))
    A = collect(As); B = map(collect, Bs); out = Vector{Any}(undef, n)
    run_(i) = (out[i] = f(A[i], map(b -> b[i], B)...); nothing)
    _batch_run(run_, Float64[cost(a) for a in A])
    map(identity, out)
end
_batch_cost(A::AbstractMatrix) = Float64(length(A)) * minimum(size(A))
_batch_cost(A) = Float64(length(A))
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

"""
    lu_batch!(As) -> [(ipiv, info), ...]

[`lu_ozaki!`](@ref) of all matrices in `As`, real or complex and of any sizes, in place and on all threads (see [`batch_map`](@ref)). Solve with
`lu_solve!(B, As[i], ipiv)`. For `LU` objects: `batch_map(lu, As)`.
"""
lu_batch!(As) = batch_map(lu_ozaki!, As)
