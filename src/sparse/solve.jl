# Sparse linear systems: many matrices with nonzeros at the same places by elimination and back substitution, and one matrix by
# iterative refinement of a Float64 factorization (the factorization itself is in the extension for SparseArrays).
"""
    SparseSolver(A::SparseMatrixCSC; nrhs=1)

Order of elimination for the systems `A X = B` with `nrhs` right-hand sides, for all matrices with nonzeros at the same places as `A`.
Pivots are chosen once, by a sparse LU factorization of `A` in Float64 (`using SparseArrays` is needed); so `A` should be a typical one of the
matrices. [`sparse_solve`](@ref) then takes the nonzeros of each matrix.
"""
struct SparseSolver
    S::SparseElimination
    n::Int
    nrhs::Int
    nnz::Int
    back::Vector{Int}           # rows in the order of the back substitution
    col::Vector{Int}            # for each entry of a pivot row: the unknown (> 0), or minus the right-hand side
    unknown::Vector{Int}        # pivot column of each row
end
Base.show(io::IO, F::SparseSolver) = print(io, "SparseSolver(", F.n, " unknowns, ", F.nnz, " nonzeros, ", F.S.ops, " multiply-adds)")

"rowptr, cols, par: the matrix by rows, with the place of each entry in the list of nonzeros; row p[i] eliminates column q[i]."
function SparseSolver(n::Int, rowptr, cols, par, p::AbstractVector{<:Integer}, q::AbstractVector{<:Integer}, nrhs::Int)
    nz = length(cols); ptr = [1]; c = Int[]; a = Int[]; f = Float64[]
    for i in p
        r = rowptr[i]:rowptr[i+1]-1
        append!(c, @view cols[r]); append!(a, @view par[r]); append!(f, ones(length(r)))
        append!(c, n .+ (1:nrhs)); append!(a, nz .+ i .+ n .* (0:nrhs-1)); append!(f, fill(-1.0, nrhs))
        push!(ptr, length(c) + 1)
    end
    useptr, use, patptr, pat = _symbolic_elimination(n + nrhs, ptr, c, q, a, f, rand(1:Int64(_P61)-1, nz + n * nrhs))
    S = SparseElimination(n + nrhs, ptr, c, q, useptr, use, patptr, pat; par=a, coef=f, keep=true)
    col = Int[]; for i in S.order; append!(col, j <= n ? j : n - j for j in @view pat[patptr[i]:patptr[i+1]-1]); end
    SparseSolver(S, n, nrhs, nz, reverse(invperm(S.order)), col, Int.(q[S.order]))
end

"""
    sparse_solve(F::SparseSolver, V, B)

Solutions of `A_j X_j = B_j` for the matrices `A_j` whose nonzeros (in the order of `nonzeros(A)`) are the columns of `V`; `B` has one column
for each matrix, or the size `(n, nrhs, points)`. Eight systems are solved at a time, on all threads, as in [`eliminate`](@ref).
"""
function sparse_solve(F::SparseSolver, V::AbstractMatrix, B::AbstractArray)
    T = float(promote_type(eltype(V), eltype(B))); np = size(V, 2)
    size(V, 1) == F.nnz || throw(DimensionMismatch("the matrices have $(F.nnz) nonzeros, not $(size(V, 1))"))
    size(B) == (F.n, F.nrhs, np) || (F.nrhs == 1 && size(B) == (F.n, np)) || throw(DimensionMismatch("right-hand sides of size $(size(B)) do not fit"))
    X = similar(B, T); b = _lazy_arith(T)
    b === nothing && throw(ArgumentError("sparse_solve needs Float64x2 to Float64x4, WideFloat or complex numbers of these types, not $T"))
    isempty(X) || _ifma_call(_solve_lazy!, b, reshape(X, F.n, F.nrhs, np), F, V, reshape(B, F.n * F.nrhs, np))
    X
end
sparse_solve(F::SparseSolver, v::AbstractVector, b::AbstractVector) = vec(sparse_solve(F, reshape(v, :, 1), reshape(b, :, 1)))
function _solve_lazy!(b::B, X::AbstractArray{T,3}, F::SparseSolver, V, R) where {B,T}
    put(b, work, js, _) = begin
        x = Vector{_NT8}(undef, _nval(b) * F.n); nv = 64_nval(b)
        for r in 1:F.nrhs
            _back_substitute8!(b, x, F, work, r)
            GC.@preserve x for i in 1:F.n
                y = _load_val(b, pointer(x) + nv * (i - 1))
                for l in 1:8; (l == 1 || js[l] != js[l-1]) && (X[i, r, js[l]] = _to_lane(b, y, l)); end
            end
        end
    end
    _eliminate_points(_ -> b, (k, j) -> convert(T, k <= F.nnz ? V[k, j] : R[k-F.nnz, j])::T, put, F.S, size(V, 2))
end
"Unknown of row i = sum of (kept entry) x (later unknown), with the value 1 for right-hand side r."
function _back_substitute8!(b::B, x::Vector{_NT8}, F::SparseSolver, work::_SparseWork, r::Int) where {B}
    S = F.S; v = work.v; nv = 64_nval(b); one_ = _value(b, 1.0)
    GC.@preserve x v @inbounds begin
        X = pointer(x) - nv; V = pointer(v) - nv
        for i in F.back
            a = _acc_zero(b); left = _max_terms(b)
            for q in S.pptr[i]:S.pptr[i+1]-1
                c = F.col[q]; c == -r || c > 0 || continue
                y = _load_val(b, V + nv * q)
                a = c > 0 ? _acc_mul(b, a, y, _load_val(b, X + nv * c)) : _acc_mul(b, a, y, one_)
                (left -= 1) == 0 && (a = _acc_carry(b, a); left = _max_terms(b) - 1)
            end
            _store_vec(X + nv * F.unknown[i], _acc_round(b, a))
        end
    end
    nothing
end

"""
    sparse_solve(A::SparseMatrixCSC, B; tol, maxiter=50)

Solution of `A X = B` in the number type of `A` and `B`: a sparse LU factorization in Float64, whose solutions are corrected with residuals
in full precision until they no longer improve (`using SparseArrays` is needed). Each step gains about 16 digits less those lost to the condition
number. If `A` is too ill-conditioned for Float64 (condition number above about 10¹⁵), the elimination is done in full precision instead.
"""
function sparse_solve end

"Corrections x += solve(b - A x) until they stop shrinking; false if they do not converge. residual!(r, x); solve(r) in Float64."
function _refine_solution!(x::AbstractVector{T}, r::AbstractVector{T}, residual!::F, solve::G, maxiter::Int) where {T,F,G}
    last_ = Inf; goal = Float64(eps(real(T)))
    for _ in 1:maxiter
        s = maximum(abs, r; init=zero(real(T))); iszero(s) && return true
        isfinite(s) || return false
        d = solve(map(y -> _to_double(y / s), r)); all(isfinite, d) || return false
        x .+= T.(d) .* s; residual!(r, x)
        nx = maximum(abs, x); e = iszero(nx) ? 0.0 : Float64(T <: Complex ? real(s * maximum(abs, d) / nx) : s * maximum(abs, d) / nx)      # size of this correction
        e <= goal && return true
        e < last_ / 2 || return last_ < 2^10 * goal
        last_ = e
    end
    false
end
_to_double(x::Real) = Float64(x)
_to_double(x::Complex) = complex(Float64(real(x)), Float64(imag(x)))
