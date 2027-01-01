# A X = B for a dense square A by iterative refinement: LU factorization in Float64, residuals in the full type.
# The classical method (Wilkinson, 1963; LAPACK's dsgesv with Float32 and Float64); the cubic work is one Float64 LU,
# each step is one product A X and one Float64 solve and gains about 16 digits less those lost to the condition number.
"""
    solve_refine(A, B; maxiter=50) -> (X, info)

Solution of `A X = B` for a square matrix `A` in the number type of `A` and `B`: an LU factorization of `A` in Float64, whose solutions are
corrected with residuals in full precision until `‖b - A x‖ ≤ √n ε ‖A‖ ‖x‖` (maximum norms, ε of the type) for every column. If that fails (`A` too
ill-conditioned for Float64, condition number above about 10¹⁵, or elements outside its range), `A` is factored in full precision with
[`lu_ozaki!`](@ref). `A` and `B` are not changed.

`info.iterations` is the number of corrections and `info.fallback` whether the full-precision factorization was used. For several systems with the
same matrix pass all right-hand sides together. `lu_ozaki!` and `lu_solve!` are the better choice when `A` is known to be ill-conditioned or when
the factorization is needed again later.
"""
function solve_refine(A::AbstractMatrix, B::AbstractVecOrMat; maxiter::Integer=50)
    n = LinearAlgebra.checksquare(A)
    size(B, 1) == n || throw(DimensionMismatch("A has $n rows, B has $(size(B, 1))"))
    T = float(promote_type(eltype(A), eltype(B)))
    T <: Union{BigFloat,Complex{BigFloat}} || return _solve_refine(T, A, B, n, Int(maxiter))
    M = Matrix{T}(A); setprecision(() -> _solve_refine(T, M, B, n, Int(maxiter)), BigFloat, _prec(M))      # work at the precision of A
end

function _solve_refine(::Type{T}, A, B, n::Int, maxiter::Int) where {T}
    M = Matrix{T}(A); X = zeros(T, n, size(B, 2)); R = fresh(Matrix{T}(reshape(B, n, :)))
    it = isempty(X) ? 0 : _refine_dense!(X, R, M, Matrix{T}(reshape(B, n, :)), maxiter)
    if it < 0
        F = fresh(M); ipiv, k = lu_ozaki!(F); k == 0 || throw(SingularException(k))
        X = lu_solve!(fresh(Matrix{T}(reshape(B, n, :))), F, ipiv)
    end
    B isa AbstractVector ? vec(X) : X, (iterations=abs(it), fallback=it < 0)
end

_to_double(x::Real) = Float64(x)
_to_double(x::Complex) = complex(Float64(real(x)), Float64(imag(x)))

"Corrections of all columns of X (zero at the start, residuals R = B); their number, negative if the residuals stop falling above the goal."
function _refine_dense!(X::Matrix{T}, R::Matrix{T}, A::Matrix{T}, B::Matrix{T}, maxiter::Int) where {T}
    n, c = size(X); D = map(_to_double, A); all(isfinite, D) || return -1
    goal = real(T)(sqrt(n) * maximum(sum(abs, D; dims=2))) * eps(real(T))      # in the full type: eps may be below the range of Float64
    F = lu!(D; check=false); issuccess(F) || return -1
    last_ = zeros(real(T), c); d = Matrix{T <: Complex ? ComplexF64 : Float64}(undef, n, c); scale = zeros(real(T), c)
    for it in 1:maxiter
        for j in 1:c
            s = scale[j] = maximum(abs, view(R, :, j)); isfinite(s) || return -it
            for i in 1:n; d[i, j] = iszero(s) ? 0.0 : _to_double(R[i, j] / s); end
        end
        ldiv!(F, d); all(isfinite, d) || return -it
        Threads.@threads for j in 1:c; for i in 1:n; X[i, j] += T(d[i, j]) * scale[j]; end; end
        R = mul!(fresh(B), A, X, -one(T), one(T)); done = true
        for j in 1:c
            r = maximum(abs, view(R, :, j)); x = maximum(abs, view(X, :, j)); iszero(r) && continue
            iszero(x) && return -it
            e = r / x; e <= goal && continue
            isfinite(e) && (it == 1 || 2e < last_[j]) || return -it
            last_[j] = e; done = false
        end
        done && return it
    end
    -maxiter
end
