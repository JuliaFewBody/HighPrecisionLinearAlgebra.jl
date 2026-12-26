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
"""
    lu_batch!(As) -> [(ipiv, info), ...]

[`lu_ozaki!`](@ref) of all matrices in `As`, real or complex and of any sizes, in place and on all threads (see [`batch_map`](@ref)). Solve with
`lu_solve!(B, As[i], ipiv)`. For `LU` objects: `batch_map(lu, As)`.
"""
lu_batch!(As) = batch_map(lu_ozaki!, As)

"Other number types, real or complex: C_i ← C_i ± A_i B_i with `gemm_ozaki!`, the products at the same time."
gemm_ozaki_batch!(Cs::AbstractVector{<:AbstractMatrix}, As::AbstractVector{<:AbstractMatrix}, Bs::AbstractVector{<:AbstractMatrix}; kw...) =
    (_check_batch(Cs, As, Bs); _gemm_each!(Cs, As, Bs; kw...))
gemm_ozaki_batch!(Cs::AbstractVector{<:AbstractMatrix}, As::AbstractVector{<:AbstractMatrix}, B::AbstractMatrix{<:Number}; kw...) =
    gemm_ozaki_batch!(Cs, As, fill(B, length(As)); kw...)
