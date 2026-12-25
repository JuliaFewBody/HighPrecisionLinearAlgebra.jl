# Dense matrices of other real number types. The kernels of this package work on BigFloat and MultiFloat; a matrix of
# another type is copied into BigFloat storage of the same precision, computed there, and copied back, so that a function
# returns the type it was given. The copies cost O(n²), the work is O(n³). `@number_type T` turns this on for a type.

"""
    HighPrecisionLinearAlgebra.@number_type T

Let the functions of this package accept dense matrices whose elements are of the real number type `T` (or a subtype), and
return results of that type: `A * B`, `mul!`, `cholesky`, `lu`, `qr`, `eigen`, `eigvals`, `svd`, `svdvals`, `A \\ B` with
triangular `A`, and `gemm_ozaki!`, `chol_lower_ozaki!`, `chol_lower_crt_left!`, `trsm_lower_ozaki!`. `precision(T)` must give
the number of bits, and `T(::BigFloat)` and `BigFloat(::T; precision)` must convert. Call it once, in the package that
defines `T` or in an extension. It is already done for the numbers of WideFloats.jl.
"""
macro number_type(T)
    X = esc(T)
    H = @__MODULE__
    quote
        LinearAlgebra.mul!(C::StridedMatrix{X}, A::$H._HPMat{X}, B::$H._HPMat{X}, α::Number, β::Number) where {X<:$X} = $H._nt_mul!(C, A, B, α, β)
        LinearAlgebra.mul!(C::StridedMatrix{X}, A::$H._HPStruct{X}, B::$H._HPAny{X}, α::Number, β::Number) where {X<:$X} = $H._hp_struct_mul!(C, A, B, α, β)
        LinearAlgebra.mul!(C::StridedMatrix{X}, A::$H._HPMat{X}, B::$H._HPStruct{X}, α::Number, β::Number) where {X<:$X} = $H._hp_struct_mul!(C, A, B, α, β)
        LinearAlgebra.mul!(y::StridedVector{X}, A::$H._HPMat{X}, x::StridedVector{X}, α::Number, β::Number) where {X<:$X} = $H._nt_mv!(y, A, x, α, β)
        LinearAlgebra.ldiv!(A::$H._HPTri{X}, B::StridedMatrix{X}) where {X<:$X} = $H._nt_ldiv!(A, B)
        LinearAlgebra.ldiv!(C::StridedMatrix{X}, A::$H._HPTri{X}, B::StridedMatrix{X}) where {X<:$X} =
            (axes(C) == axes(B) || throw(DimensionMismatch("C and B have different sizes")); C === B || copyto!(C, B); $H._nt_ldiv!(A, C))
        LinearAlgebra.cholesky!(A::$H._HPSymH{X}, p::LinearAlgebra.NoPivot=LinearAlgebra.NoPivot(); check::Bool=true) where {X<:$X} = $H._nt_cholesky!(A, p, check)
        LinearAlgebra.lu!(A::StridedMatrix{X}, p::LinearAlgebra.RowMaximum; check::Bool=true, allowsingular::Bool=false) where {X<:$X} = $H._nt_lu!(A, p, check, allowsingular)
        LinearAlgebra.qr!(A::StridedMatrix{X}, p::LinearAlgebra.NoPivot) where {X<:$X} = $H._nt_qr!(A, p)
        LinearAlgebra.qr!(A::StridedMatrix{X}, p::LinearAlgebra.ColumnNorm) where {X<:$X} = $H._nt_qr!(A, p)
        LinearAlgebra.eigen!(A::$H._HPSymEig{X}; kw...) where {X<:$X} = $H._nt_eigen(X, B -> eigen!(B; kw...), A)
        LinearAlgebra.eigen!(A::$H._HPSymEig{X}, B::$H._HPSymEig{X}; kw...) where {X<:$X} = $H._nt_eigen(X, (P, Q) -> eigen!(P, Q; kw...), A, B)
        LinearAlgebra.eigen!(A::StridedMatrix{X}; kw...) where {X<:$X} = $H._nt_eigen(X, B -> eigen!(B; kw...), A)
        LinearAlgebra.eigen!(A::StridedMatrix{X}, B::StridedMatrix{X}; kw...) where {X<:$X} = $H._nt_eigen(X, (P, Q) -> eigen!(P, Q; kw...), A, B)
        LinearAlgebra.eigvals!(A::$H._HPSymEig{X}; kw...) where {X<:$X} = $H._nt_out(X, $H._nt_big(B -> eigvals!(B; kw...), A))
        LinearAlgebra.svd!(A::StridedMatrix{X}; kw...) where {X<:$X} =
            (F = $H._nt_big(B -> svd!(B; kw...), A); LinearAlgebra.SVD($H._nt_out(X, F.U), $H._nt_out(X, F.S), $H._nt_out(X, F.Vt)))
        LinearAlgebra.svdvals!(A::StridedMatrix{X}; kw...) where {X<:$X} = $H._nt_out(X, $H._nt_big(B -> svdvals!(B; kw...), A))
        $H.gemm_ozaki!(C::AbstractMatrix{X}, A::AbstractMatrix{X}, B::AbstractMatrix{X}; sub::Bool=false, kw...) where {X<:$X} = $H._nt_gemm!(C, A, B, sub; kw...)
        $H.chol_lower_ozaki!(A::StridedMatrix{X}; kw...) where {X<:$X} = $H._nt_chol!($H.chol_lower_ozaki!, A; kw...)
        $H.chol_lower_crt_left!(A::StridedMatrix{X}; kw...) where {X<:$X} = $H._nt_chol!($H.chol_lower_crt_left!, A; kw...)
        $H.trsm_lower_ozaki!(Y::StridedMatrix{X}, L::StridedMatrix{X}; kw...) where {X<:$X} = $H._nt_trsm!(Y, L; kw...)
    end
end

nbits_of(::Type{T}) where {T<:AbstractFloat} = precision(T)

_nt_new(::Type{X}) where {X} = BigFloat(; precision=precision(X))
# BigFloat copies of the arguments (only the stored triangle of a symmetric or triangular one), all objects new
_nt_in(A::StridedVecOrMat{X}) where {X} = _hp_setall!((i, j) -> _put!(_nt_new(X), A[i, j]), similar(A, BigFloat))
function _nt_in(A::Union{_HPSymEig{X},_HPTri{X}}) where {X}
    P = parent(A); up = A isa Union{UpperTriangular,UnitUpperTriangular} || A isa Union{Symmetric,Hermitian} && A.uplo == 'U'
    B = _hp_setall!((i, j) -> (up ? i <= j : i >= j) ? _put!(_nt_new(X), P[i, j]) : BigFloat(0; precision=precision(X)), similar(P, BigFloat))
    A isa Symmetric ? Symmetric(B, up ? :U : :L) : A isa Hermitian ? Hermitian(B, up ? :U : :L) : Base.typename(typeof(A)).wrapper(B)
end
_nt_back!(A, B) = _hp_setall!((i, j) -> _get(eltype(A), B[i, j]), A)
_nt_out(::Type{X}, B::AbstractArray{BigFloat}) where {X} = _nt_back!(Array{X}(undef, size(B)), B)
_nt_out(::Type{X}, B::AbstractArray{Complex{BigFloat}}) where {X} = Complex{X}.(B)
"f(copies of the matrices in BigFloat), at the precision of their type"
_nt_big(f, A::AbstractMatrix{X}...) where {X} = setprecision(() -> f(map(_nt_in, A)...), BigFloat, precision(X))
_nt_generic(n) = _MATMUL[] === :generic || n < _LA_LU_MIN
# LinearAlgebra's methods are used also for extreme exponents: Julia widens the exponent range of MPFR on one thread only

_nt_eigen(::Type{X}, f, A...) where {X} = _nt_wrap(X, _nt_big(f, A...))
_nt_wrap(::Type{X}, F::LinearAlgebra.Eigen) where {X} = LinearAlgebra.Eigen(_nt_out(X, F.values), _nt_out(X, F.vectors))
_nt_wrap(::Type{X}, F::LinearAlgebra.GeneralizedEigen) where {X} = LinearAlgebra.GeneralizedEigen(_nt_out(X, F.values), _nt_out(X, F.vectors))

function _nt_packed(A::AbstractMatrix{X}) where {X}
    m, n = size(A); P = PackedMatrix(m, n; precision=precision(X))
    GC.@preserve P _foreach_chunk(1:n) do js
        @inbounds for j in js, i in 1:m
            _put!(_el(P, i, j), A[i, j])
        end
    end
    P
end
"C ← C ± A B: the exact product, rounded once to the precision of the type, then added"
function _nt_gemm!(C::AbstractMatrix{X}, A, B, sub; kw...) where {X}
    M, K = size(A); K2, N = size(B)
    K == K2 && size(C) == (M, N) || throw(DimensionMismatch("C $(size(C)) ≠ A $(size(A)) × B $(size(B))"))
    (M == 0 || N == 0 || K == 0) && return C
    _check_alias(C, A, B)
    _allfinite(A) && _allfinite(B) || return gemm_mt!(C, A, B; sub)
    _wide_mul_direct!(C, A, B, sub; kw...) && return C
    P = PackedMatrix(M, N; precision=precision(X))
    setprecision(() -> _bf_inside(() -> gemm_ozaki!(P, _nt_packed(A), _nt_packed(B); kw...)), BigFloat, precision(X))
    GC.@preserve P _foreach_chunk(1:N) do js
        @inbounds for j in js, i in 1:M
            p = _get(X, _el(P, i, j)); c = C[i, j]
            C[i, j] = sub ? c - p : iszero(c) ? p : c + p
        end
    end
    C
end
function _nt_mul!(C::StridedMatrix{X}, A, B, α, β) where {X}
    mode = _MATMUL[]
    mode === :generic && return invoke(LinearAlgebra.mul!, Tuple{AbstractMatrix,AbstractVecOrMat,AbstractVecOrMat,Number,Number}, C, A, B, α, β)
    M, K = size(A); K2, N = size(B)
    K == K2 && size(C) == (M, N) || throw(DimensionMismatch(lazy"C $(size(C)) ≠ A $(size(A)) × B $(size(B))"))
    !isempty(C) && (Base.mightalias(C, A) || Base.mightalias(C, B)) && throw(ArgumentError("output matrix must not be aliased with input matrix"))
    iszero(β) ? fill!(C, zero(X)) : isone(β) || (C .*= X(β))
    iszero(α) && return C
    meth = mode === :auto ? matmul_method(BigFloat, M, N, K; bits=precision(X)) : mode
    P = isone(α) || α == -1 ? C : zeros(X, size(C))
    _hp_gemm!(P, A, B, α == -1, meth)
    P === C || (C .+= X(α) .* P)
    C
end
function _nt_mv!(y, A, x, α, β)
    _MATMUL[] === :generic && return invoke(LinearAlgebra.mul!, Tuple{AbstractVector,AbstractVecOrMat,AbstractVector,Number,Number}, y, A, x, α, β)
    M, K = size(A)
    length(x) == K && length(y) == M || throw(DimensionMismatch(lazy"y has length $(length(y)), A has size $(size(A)), x has length $(length(x))"))
    !isempty(y) && (Base.mightalias(y, A) || Base.mightalias(y, x)) && throw(ArgumentError("output vector must not be aliased with input"))
    _hp_mv!(y, A, x, α, β)
end

_wide_direct!(A; kw...) = nothing            # WideFloat: factor/cholesky_left_wide.jl
_wide_mul_direct!(C, A, B, sub; kw...) = false          # WideFloat: products/gemm_wide.jl
_wide_lu_direct!(A) = nothing                # WideFloat: factor/lu_left_wide.jl
"Cholesky `f!` on the lower triangle, of WideFloat numbers as they are, else on a packed copy (A then stays unchanged if it is not positive definite)."
function _nt_chol!(f!, A::StridedMatrix{X}; kw...) where {X}
    info = f! === chol_lower_crt_left! ? _wide_direct!(A; kw...) : nothing
    info === nothing || return info == 0
    P = _nt_sym(A, false); ok = f!(P; kw...)
    ok && _nt_sym_back!(A, P, false)
    ok
end
function _nt_sym(A::StridedMatrix{X}, up::Bool) where {X}
    M = LinearAlgebra.checksquare(A); P = SymPacked(M; precision=precision(X))
    GC.@preserve P _foreach_tri_cols(M) do js
        @inbounds for j in js, i in j:M
            _put!(_el(P, i, j), up ? A[j, i] : A[i, j])
        end
    end
    P
end
function _nt_sym_back!(A::StridedMatrix{X}, P::SymPacked, up::Bool) where {X}
    M = P.M
    GC.@preserve P _foreach_tri_cols(M) do js
        @inbounds for j in js, i in j:M
            x = _get(X, _el(P, i, j)); up ? (A[j, i] = x) : (A[i, j] = x)
        end
    end
    A
end
function _nt_cholesky!(A::_HPSymH{X}, p, check::Bool) where {X}
    P = parent(A); n = LinearAlgebra.checksquare(P); up = A.uplo == 'U'
    (_nt_generic(n) || _lower_code(up ? transpose(P) : P) == 2) && return invoke(LinearAlgebra.cholesky!, Tuple{_LA_SYMH,LinearAlgebra.NoPivot}, A, p; check)
    info = _wide_direct!(up ? transpose(P) : P)
    if info !== nothing
        check && LinearAlgebra.checkpositivedefinite(info)
        return LinearAlgebra.Cholesky(P, A.uplo, info)
    end
    S = _nt_sym(P, up)
    ok = n < _chol_left_from() ? chol_lower_ozaki!(S) : chol_lower_crt_left!(S)
    info = ok ? 0 : _chol_info(S)
    _nt_sym_back!(P, S, up)
    check && LinearAlgebra.checkpositivedefinite(info)
    LinearAlgebra.Cholesky(P, A.uplo, info)
end
function _nt_lu!(A::StridedMatrix{X}, p, check::Bool, allowsingular::Bool) where {X}
    (_nt_generic(min(size(A)...)) || !_allfinite(A)) && return LinearAlgebra.generic_lufact!(A, p; check, allowsingular)
    ipiv = _wide_lu_direct!(A)
    ipiv === nothing || return LinearAlgebra.LU{X,typeof(A),typeof(ipiv)}(A, ipiv, 0)
    F = _nt_big(B -> lu!(B, p; check, allowsingular), A)
    _nt_back!(A, F.factors)
    LinearAlgebra.LU{X,typeof(A),typeof(F.ipiv)}(A, F.ipiv, F.info)
end
function _nt_qr!(A::StridedMatrix{X}, p) where {X}
    piv = p isa LinearAlgebra.ColumnNorm
    (_nt_generic(min(size(A)...)) || !_allfinite(A)) && return piv ? LinearAlgebra.qrfactPivotedUnblocked!(A) : LinearAlgebra.qrfactUnblocked!(A)
    X <: WideFloat && return _hp_qr!(A, p)                                    # as it is, with `_nt_gemm!`
    F = _nt_big(B -> qr!(B, p), A)
    _nt_back!(A, F.factors); τ = _nt_out(X, F.τ)
    piv ? LinearAlgebra.QRPivoted{X,typeof(A),typeof(τ),typeof(F.jpvt)}(A, τ, F.jpvt) : LinearAlgebra.QR{X,typeof(A),typeof(τ)}(A, τ)
end
function _nt_ldiv!(A::_HPTri{X}, B::StridedMatrix{X}) where {X}
    n = size(A, 1)
    size(B, 1) == n || throw(DimensionMismatch(lazy"A has size $(size(A)), B has $(size(B, 1)) rows"))
    (_nt_generic(n) || size(B, 2) < (X <: WideFloat ? 4 : _LA_LU_MIN)) && return invoke(LinearAlgebra.ldiv!, Tuple{LinearAlgebra.UpperOrLowerTriangular,AbstractVecOrMat}, A, B)
    Base.mightalias(B, parent(A)) && throw(ArgumentError("B must not be aliased with A"))
    X <: WideFloat && (_check_diag(A); return _trsolve!(B, A))                 # as it is, with `_nt_gemm!`
    _nt_back!(B, setprecision(() -> ldiv!(_nt_in(A), _nt_in(B)), BigFloat, precision(X)))
end
function _nt_trsm!(Y::StridedMatrix{X}, L::StridedMatrix{X}; kw...) where {X}
    M = size(Y, 1)
    size(L) == (M, M) || throw(DimensionMismatch("L is $(size(L)), Y has $M rows"))
    min(M, size(Y, 2)) < _LA_LU_MIN && return ltri_solve!(Y, L)
    X <: WideFloat && return invoke(trsm_lower_ozaki!, Tuple{AbstractMatrix{X},AbstractMatrix{X}}, Y, L; kw...)
    _nt_back!(Y, setprecision(() -> trsm_lower_ozaki!(_nt_in(Y), parent(_nt_in(LowerTriangular(L))); kw...), BigFloat, precision(X)))
end
# `F \ B` and `inv(F)`: both triangles at once, since the solve with L needs the sizes of the rows of U (`_lu_solve_lower!`)
function LinearAlgebra.ldiv!(F::LinearAlgebra.LU{X,<:StridedMatrix{X}}, B::StridedMatrix{X}) where {X<:WideFloat}
    n = LinearAlgebra.checksquare(F.factors)
    (_nt_generic(n) || size(B, 2) < 4) && return invoke(LinearAlgebra.ldiv!, Tuple{LinearAlgebra.LU,AbstractVecOrMat}, F, B)
    F.info > 0 && throw(SingularException(F.info))
    _check_diag(UpperTriangular(F.factors))
    lu_solve!(B, F.factors, convert(Vector{Int}, F.ipiv))
end
