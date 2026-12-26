# Methods for SparseMatrixCSC
module HighPrecisionLinearAlgebraSparseArraysExt
using HighPrecisionLinearAlgebra, SparseArrays, LinearAlgebra
using HighPrecisionLinearAlgebra: _refine_solution!, _to_double
import HighPrecisionLinearAlgebra: SparseElimination, SparseSolver, sparse_solve

"The matrix by rows: row pointers, columns, and the place of each entry in nonzeros(A)."
function by_rows(A::SparseMatrixCSC)
    m, n = size(A); ptr = zeros(Int, m + 1); ptr[1] = 1
    for i in rowvals(A); ptr[i+1] += 1; end
    cumsum!(ptr, ptr); next = copy(ptr); col = zeros(Int, nnz(A)); par = zeros(Int, nnz(A))
    for j in 1:n, k in nzrange(A, j); i = rowvals(A)[k]; col[next[i]] = j; par[next[i]] = k; next[i] += 1; end
    ptr, col, par
end

function SparseElimination(M::SparseMatrixCSC, pivots::AbstractVector{<:Integer})
    length(pivots) == size(M, 1) || throw(DimensionMismatch("one pivot column is needed for each of the $(size(M, 1)) rows (0 for results)"))
    ptr, col, par = by_rows(M)
    SparseElimination(size(M, 2), ptr, col, pivots; par)
end

in_double(A::SparseMatrixCSC) = SparseMatrixCSC(size(A)..., Int.(A.colptr), Int.(rowvals(A)), map(_to_double, nonzeros(A)))
function SparseSolver(A::SparseMatrixCSC; nrhs::Integer=1)
    n = LinearAlgebra.checksquare(A)
    SparseSolver(A, lu(in_double(A); check=false), n, Int(nrhs))
end
function SparseSolver(A::SparseMatrixCSC, F, n::Int, nrhs::Int)
    issuccess(F) || throw(SingularException(0))
    SparseSolver(n, by_rows(A)..., F.p, F.q, nrhs)
end

function sparse_solve(A::SparseMatrixCSC, B::AbstractVecOrMat; maxiter::Integer=50)
    n = LinearAlgebra.checksquare(A); size(B, 1) == n || throw(DimensionMismatch("A has $n rows, B has $(size(B, 1))"))
    T = float(promote_type(eltype(A), eltype(B))); X = zeros(T, size(B)); ptr, col, par = by_rows(A); nz = nonzeros(A)
    F = lu(in_double(A); check=false)
    issuccess(F) || throw(SingularException(0))
    for j in axes(B, 2)
        x = view(X, :, j); b = view(B, :, j); r = Vector{T}(b)
        residual!(r, x) = Threads.@threads for i in 1:n
            s = T(b[i]); @inbounds for k in ptr[i]:ptr[i+1]-1; s -= nz[par[k]] * x[col[k]]; end
            r[i] = s
        end
        _refine_solution!(x, r, residual!, d -> F \ d, Int(maxiter)) && continue
        S = SparseSolver(n, ptr, col, par, F.p, F.q, 1)
        x .= sparse_solve(S, nz, Vector{T}(b))
    end
    X
end
end
