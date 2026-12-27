# LinearAlgebra integration for triangular solves: after `using HighPrecisionLinearAlgebra`, `A \ B`, `ldiv!(A, B)` and
# `ldiv!(C, A, B)` with A an `UpperTriangular`, `LowerTriangular`, `UnitUpperTriangular` or `UnitLowerTriangular` wrapping
# a dense strided matrix of MultiFloat (Float64x2 … x8) or BigFloat elements, and B a strided vector or matrix of the same
# type, use the recursive block solvers (`trsm_upper!`, `trsm_lower_unit!`, `trsm_lower_ozaki!`): the off-diagonal blocks
# are matrix products (Ozaki or the plain product, chosen by the time model), the diagonal blocks are solved by substitution.
# As LinearAlgebra's generic method: a zero on a non-unit diagonal throws `SingularException`, and BigFloat results are new
# objects at the current `precision(BigFloat)` (B's old elements, possibly shared elsewhere, are not changed).
# `set_matmul!(:generic)` restores LinearAlgebra's own method.

const _HPTri{T} = Union{UpperTriangular{T,<:StridedMatrix{T}},LowerTriangular{T,<:StridedMatrix{T}},
                        UnitUpperTriangular{T,<:StridedMatrix{T}},UnitLowerTriangular{T,<:StridedMatrix{T}}}

function LinearAlgebra.ldiv!(A::_HPTri{T}, B::StridedVecOrMat{T}) where {T<:_HPReal}
    _MATMUL[] === :generic && return (_generic(LinearAlgebra.ldiv!, Tuple{LinearAlgebra.UpperOrLowerTriangular,AbstractVecOrMat}, A, B); B)
    n = size(A, 1)
    size(B, 1) == n || throw(DimensionMismatch(lazy"A has size $(size(A)), B has $(size(B, 1)) rows"))
    !isempty(B) && Base.mightalias(B, parent(A)) && throw(ArgumentError("B must not be aliased with A"))
    _check_diag(A)
    T === BigFloat && _ldiv_fresh!(B)
    Bm = B isa AbstractVector ? reshape(B, :, 1) : B
    _bf_inside(() -> _late(_trsolve!, Bm, A))
    B
end

function LinearAlgebra.ldiv!(C::StridedVecOrMat{T}, A::_HPTri{T}, B::StridedVecOrMat{T}) where {T<:_HPReal}
    _MATMUL[] === :generic && return (_generic(LinearAlgebra.ldiv!, Tuple{AbstractVecOrMat,LinearAlgebra.AbstractTriangular,AbstractVecOrMat}, C, A, B); C)
    size(C) == size(B) || throw(DimensionMismatch(lazy"C has size $(size(C)), B has size $(size(B))"))
    C === B || copyto!(C, B)                     # BigFloat: shares B's elements until ldiv! replaces them
    ldiv!(A, C)
end

_check_diag(A) = nothing
function _check_diag(A::Union{UpperTriangular,LowerTriangular})
    P = parent(A)
    for j in axes(P, 1)
        iszero(P[j, j]) && throw(SingularException(j))
    end
end

# BigFloat: new element objects at the current precision (the solvers update elements in place)
function _ldiv_fresh!(B::AbstractVecOrMat{BigFloat})
    prec = precision(BigFloat)
    @inbounds for i in eachindex(B)
        B[i] = _bf_copy(B[i], prec)
    end
    B
end


# LinearAlgebra integration for LU (2026-12-12): `lu!(A, RowMaximum())`, and so `lu(A)`, `A \ B` and `factorize(A)` for a
# square non-symmetric A, `det(A)` and `inv(A)`, with A a dense strided matrix of MultiFloat or BigFloat elements, use
# `lu_ozaki!` (`method=:auto`, which keeps `:recursive` for rows of very different size) and return LinearAlgebra's `LU`
# (the pivots in the getrf layout, as `lu_ozaki!` gives them). Before, these ran LinearAlgebra's unblocked elimination:
# Float64x2 n = 600 on one thread 0.128 s against 0.033 s, and it does not use threads. Below `_LA_LU_MIN` rows or
# columns the generic method stays. As the generic method: non-finite entries throw with `check`, a zero pivot throws
# `SingularException` with `check` unless `allowsingular`, and BigFloat elements become new objects at the current
# `precision(BigFloat)` first (`lu(A)` copies A with its elements shared, and `lu_ozaki!` updates elements in place).
# `set_matmul!(:generic)` restores the generic method.
const _LA_LU_MIN = 16

function LinearAlgebra.lu!(A::StridedMatrix{T}, ::LinearAlgebra.RowMaximum; check::Bool=true,
                           allowsingular::Bool=false) where {T<:_HPReal}
    if _MATMUL[] === :generic || min(size(A)...) < _LA_LU_MIN
        return _late(LinearAlgebra.generic_lufact!, A, LinearAlgebra.RowMaximum(); check, allowsingular)::LinearAlgebra.LU{T,typeof(A),Vector{Int}}
    end
    check && LinearAlgebra.LAPACK.chkfinite(A)
    T === BigFloat && _ldiv_fresh!(A)
    ipiv, info = _bf_inside(() -> _late(lu_ozaki!, A)::Tuple{Vector{Int},Int})
    check && info > 0 && !allowsingular && throw(SingularException(info))
    LinearAlgebra.LU{T,typeof(A),typeof(ipiv)}(A, ipiv, info)
end

# LinearAlgebra integration for QR (2026-12-12): `qr!(A, NoPivot())`, and so `qr(A)` and `qr!(A)`, with A a dense strided
# matrix of MultiFloat or BigFloat elements, use `qr_ozaki!` (`method=:auto`) and return LinearAlgebra's `QR` (the
# reflectors below the diagonal, τ = the diagonal of each block of T: Q_b = I − V_b T_b V_bᵀ is the product of the
# H_j = I − τ_j v_j v_jᵀ of its columns). Before, these ran LinearAlgebra's unblocked Householder loop on one thread.
# `F.Q`, `F \ b` (least squares), `F.R` work as for the generic result. Below `_LA_LU_MIN` rows or columns, and with
# `set_matmul!(:generic)`, the generic method stays. BigFloat elements become new objects at the current
# `precision(BigFloat)` first, as in `lu!` above. Pivoted QR (`ColumnNorm()`): below.
LinearAlgebra.qr!(A::StridedMatrix{T}, p::LinearAlgebra.NoPivot) where {T<:_HPReal} = _hp_qr!(A, p)
LinearAlgebra.qr!(A::StridedMatrix{T}, p::LinearAlgebra.ColumnNorm) where {T<:_HPReal} = _hp_qr!(A, p)
function _hp_qr!(A::StridedMatrix{T}, ::LinearAlgebra.NoPivot) where {T}
    if _MATMUL[] === :generic || min(size(A)...) < _LA_LU_MIN
        return _late(LinearAlgebra.qrfactUnblocked!, A)::LinearAlgebra.QR{T,typeof(A),Vector{T}}
    end
    T === BigFloat && _ldiv_fresh!(A)
    Tm = _bf_inside(() -> _late(qr_ozaki!, A)::Matrix{T})
    k = min(size(A)...); nb = size(Tm, 1)
    τ = Vector{T}(undef, k)
    @inbounds for j in 1:k
        τ[j] = Tm[(j - 1) % nb + 1, j]
    end
    LinearAlgebra.QR{T,typeof(A),typeof(τ)}(A, τ)
end

# LinearAlgebra integration for pivoted QR (2026-12-12): `qr!(A, ColumnNorm())`, and so `qr(A, ColumnNorm())` and `A \ b`
# for non-square A, with A a dense strided matrix of MultiFloat or BigFloat elements. Before, LinearAlgebra's unblocked
# loop on one thread (Apple M6, 8 threads: Float64x4 1000×300 `A \ b` 2.15 s, BigFloat 212 7.4 s; `qr(A) \ b` through
# `qr_ozaki!` 0.086 / 0.18 s). The column order comes from LAPACK's pivoted QR (`geqp3`) of the Float64 rounding of A:
# its first r pivots, those whose diagonal |R₆₄[j,j]| exceeds `_QRCP_TRUST` · max(m, n) · eps(Float64) · |R₆₄[1,1]|, are
# those of a pivoted QR of A up to near-ties (relative differences below 1/`_QRCP_TRUST`). Those r columns are factored
# by `qr_ozaki!`, the rest get Qᵀ from it, and the trailing (m − r)×(n − r) block, where Float64 cannot tell the
# columns apart, gets LinearAlgebra's pivoted loop in the element type. So |R[j,j]| is non-increasing as for the generic
# method (up to those near-ties), and a matrix of numerical rank r in the element type shows it in R. With r below
# `_LA_LU_MIN` (a matrix that is nearly rank-deficient in Float64 from the start), with `set_matmul!(:generic)` and below
# `_LA_LU_MIN` rows or columns, the generic loop stays.
const _QRCP_TRUST = 1000.0
function _hp_qr!(A::StridedMatrix{T}, ::LinearAlgebra.ColumnNorm) where {T}
    m, n = size(A); k = min(m, n); unblocked(X) = _late(LinearAlgebra.qrfactPivotedUnblocked!, X)::LinearAlgebra.QRPivoted{T,typeof(X),Vector{T},Vector{Int}}
    (_MATMUL[] === :generic || k < _LA_LU_MIN) && return unblocked(A)
    A64 = Float64.(A)
    all(isfinite, A64) || return unblocked(A)     # beyond the exponents of Float64
    R64, _, jp = LinearAlgebra.LAPACK.geqp3!(A64)
    tol = _QRCP_TRUST * max(m, n) * eps(Float64) * abs(R64[1, 1])
    r = 0
    while r < k && abs(R64[r + 1, r + 1]) > tol
        r += 1
    end
    r < _LA_LU_MIN && return unblocked(A)
    T === BigFloat && _ldiv_fresh!(A)
    p = Vector{Int}(jp)
    A1 = A[:, p[1:r]]                                   # (BigFloat: the same objects, each once)
    Tm = _bf_inside(() -> _late(qr_ozaki!, A1)::Matrix{T}); nb = size(Tm, 1)
    τ = Vector{T}(undef, k)
    @inbounds for j in 1:r
        τ[j] = Tm[(j - 1) % nb + 1, j]
    end
    if r < n
        A2 = A[:, p[r+1:n]]
        _bf_inside(() -> _late(qr_mulQ!, A2, A1, Tm; trans=true))
        if r < k                                        # the columns Float64 cannot order: the generic pivoted loop
            G = unblocked(view(A2, r+1:m, :))
            q = Vector{Int}(G.jpvt)
            A2[1:r, :] = A2[1:r, q]
            p[r+1:n] = p[r+1:n][q]
            for j in r+1:k; τ[j] = G.τ[j - r]; end
        end
        copyto!(view(A, :, r+1:n), A2)
    end
    copyto!(view(A, :, 1:r), A1)
    LinearAlgebra.QRPivoted{T,typeof(A),typeof(τ),Vector{Int}}(A, τ, p)
end

# The minimum-norm solution for wide A (m < n) from `qr(A)` or `qr(A, ColumnNorm())`, and so `A \ b` for wide A
# (2026-12-12): A (P) = Q M with M = [R₁ R₂] upper trapezoidal; the solution y of M y = c = Qᵀ b with the smallest norm is
# Q₂ (R₂⁻ᵀ c; 0) for the QR factorization Mᵀ = Q₂ R₂ (`qr_ozaki!` of the n×m matrix Mᵀ), in place of LinearAlgebra's
# `_wide_qr_ldiv!`, which reduces M to triangular form by Householder reflections from the right in a loop on one thread
# (BigFloat 212 200×400: 0.84 of the 0.92 s of `A \ b`). The same solution in exact arithmetic, by orthogonal
# transformations (backward stable). `ldiv!(QR, B)` for m ≥ n, below `_LA_LU_MIN` rows, with `set_matmul!(:generic)` and
# when B has fewer than n rows (a caller of `ldiv!` that did not leave room for the solution) stays generic.
function LinearAlgebra.ldiv!(F::LinearAlgebra.QR{T,<:StridedMatrix{T}}, B::AbstractMatrix{T}) where {T<:_HPReal}
    m, n = size(F)
    if m >= n || _MATMUL[] === :generic || m < _LA_LU_MIN || size(B, 1) < n || !(B isa StridedMatrix)
        return (_generic(LinearAlgebra.ldiv!, Tuple{LinearAlgebra.QR{T},AbstractMatrix{T}}, F, B); B)
    end
    nB = size(B, 2)
    lmul!(adjoint(F.Q), view(B, 1:m, :))                  # c = Qᵀ b (BigFloat: B's objects are made new here)
    P = F.factors; prec = T === BigFloat ? precision(BigFloat) : 0
    Mt = _zeros_like(P, n, m)                             # Mᵀ, new objects
    @inbounds for i in 1:m, j in i:n
        Mt[j, i] = T === BigFloat ? _bf_copy(P[i, j], prec) : P[i, j]
    end
    Tq = qr_ozaki!(Mt)                                    # Mᵀ = Q₂ R₂
    L = _zeros_like(P, m, m)                              # R₂ᵀ
    @inbounds for j in 1:m, i in j:m
        L[i, j] = T === BigFloat ? _bf_copy(Mt[j, i], prec) : Mt[j, i]
    end
    Y = _zeros_like(P, n, nB)
    @inbounds for j in 1:nB, i in 1:m
        Y[i, j] = T === BigFloat ? _bf_copy(B[i, j], prec) : B[i, j]
    end
    ldiv!(LowerTriangular(L), view(Y, 1:m, :))           # R₂⁻ᵀ c
    qr_mulQ!(Y, Mt, Tq)                                   # Q₂ (R₂⁻ᵀ c; 0)
    @inbounds for j in 1:nB, i in 1:n
        B[i, j] = Y[i, j]
    end
    B
end

# LinearAlgebra integration for Cholesky (2026-12-12): `cholesky!(A, NoPivot())` with A a `Symmetric` or `Hermitian`
# wrapping a dense strided matrix of MultiFloat or BigFloat elements, and so `cholesky(A)` for such wrappers and for
# symmetric dense matrices (LinearAlgebra checks `ishermitian` first), use the package's Cholesky factorizations and return
# LinearAlgebra's `Cholesky` with the wrapper's `uplo` (for 'U' the upper triangle is copied to the lower one first and
# Lᵀ written back). The routine by size (Apple M6, 8 threads, 2026-12-12; Float64x2 / x4 / BigFloat 212, seconds):
# `chol_lower!` up to 64 columns (x2 n = 64: 7.6e−5 against 4.1e−4 for `chol_lower_ozaki!`), `chol_lower_ozaki!` up to
# `_LA_CHOL_LEFT` (n = 300: 0.0029 / 0.0077 / 0.0115 against 0.0042 / 0.0106 / 0.0135 for `chol_lower_crt_left!`), above
# it `chol_lower_crt_left!` (n = 1000: 0.022 / 0.052 / 0.080 against 0.034 / 0.081 / 0.119); LinearAlgebra's generic
# loop takes 0.0077 / 0.081 / 0.24 s at n = 300. As the generic method: `check` throws `PosDefException` if A is not
# positive definite; then `info` > 0 is a column where the factorization stopped (the generic method gives the first
# column whose leading minor fails, which can be earlier). BigFloat elements become new objects at the current
# `precision(BigFloat)` first. Below `_LA_LU_MIN` columns and with `set_matmul!(:generic)` the generic method stays.
const _LA_CHOL_SMALL = 64
const _LA_CHOL_LEFT = Ref(600)
# With 1 thread the right-looking routine's reconstruction of the whole trailing matrix after every panel is not spread
# over threads: `chol_lower_crt_left!` is faster from n ≈ 128 (Apple M6, 1 thread, 2026-12-12 18:45; right / left at
# n = 150: 1.22 / 1.60 / 1.63 for x2 / x4 / BigFloat 212, at n = 300: 1.71 / 1.95 / 1.99; design/t1_chol.md). 2–7
# threads: see `_LA_CHOL_LEFT4`.
const _LA_CHOL_LEFT1 = Ref(128)
# With 2–4 threads: right / left at 4 threads (Apple M6, 2026-12-12 20:01, min of 5, alternating, load average 5–9, probe
# cpu 1.0–1.2× idle): x2 n = 200 0.73–1.31, 300 1.01–1.12, 400 1.31, 600 1.53, 800 2.0; x4 n = 200 1.18–1.38,
# 300 0.91–1.11, 400 1.20, 600 1.73; BigFloat 212 n = 200 1.36, 400 1.36, 600 1.74. About equal from 200 to 350, the
# left-looking routine clearly faster from 400: 300. With 5 or more threads `_LA_CHOL_LEFT` (measured with 8).
const _LA_CHOL_LEFT4 = Ref(300)
_chol_left_from(nt::Int=_nthreads()) = nt == 1 ? _LA_CHOL_LEFT1[] : nt <= 4 ? _LA_CHOL_LEFT4[] : _LA_CHOL_LEFT[]
const _HPSymH{T} = Union{Symmetric{T,<:StridedMatrix{T}},Hermitian{T,<:StridedMatrix{T}}}
# LinearAlgebra's own `cholesky!(::Symmetric/Hermitian, ::NoPivot)` (its argument type is `SelfAdjoint` in Julia 1.12,
# `RealSymHermitian` from 1.13)
const _LA_SYMH = isdefined(LinearAlgebra, :RealSymHermitian) ? LinearAlgebra.RealSymHermitian : LinearAlgebra.SelfAdjoint

function LinearAlgebra.cholesky!(A::_HPSymH{T}, ::LinearAlgebra.NoPivot=LinearAlgebra.NoPivot();
                                 check::Bool=true) where {T<:_HPReal}
    P = parent(A); n = LinearAlgebra.checksquare(P)
    if _MATMUL[] === :generic || n < _LA_LU_MIN
        return _generic(LinearAlgebra.cholesky!, Tuple{_LA_SYMH,LinearAlgebra.NoPivot}, A, LinearAlgebra.NoPivot(); check)::LinearAlgebra.Cholesky{T,typeof(P)}
    end
    up = A.uplo == 'U'
    T === BigFloat && _fresh_tri!(P, !up)                    # (the other triangle may be undefined: `cholesky` copies one)
    up && _copy_tri!(P, true)                                 # the upper triangle into the lower one
    chol = n <= _LA_CHOL_SMALL ? chol_lower! : n < _chol_left_from() && !_wide_default(P) ? chol_lower_ozaki! : chol_lower_crt_left!
    ok = _bf_inside(() -> _late(chol, P)::Bool)
    info = ok ? 0 : _chol_info(P)
    up && _copy_tri!(P, false)                                # Lᵀ into the upper triangle
    check && LinearAlgebra.checkpositivedefinite(info)
    LinearAlgebra.Cholesky(P, A.uplo, info)
end

"""
Copy the strict upper triangle of P into the lower one (`tolower`) or the reverse (BigFloat: new objects at the current
precision, so the two triangles share none and an undefined target is fine).
"""
function _copy_tri!(P::AbstractMatrix{T}, tolower::Bool) where {T}
    n = size(P, 1); prec = precision(BigFloat)
    f = cols -> begin
        @inbounds for j in cols, i in j+1:n
            if T === BigFloat
                tolower ? (P[i, j] = _bf_copy(P[j, i], prec)) : (P[j, i] = _bf_copy(P[i, j], prec))
            else
                tolower ? (P[i, j] = P[j, i]) : (P[j, i] = P[i, j])
            end
        end
    end
    _nthreads() == 1 || n * n < _MIN_WORK ? f(1:n) : _foreach_chunk(f, 1:n)
    nothing
end

"New objects at the current precision for the lower (or upper) triangle of P with its diagonal."
function _fresh_tri!(P::AbstractMatrix{BigFloat}, lower::Bool)
    n = size(P, 1); prec = precision(BigFloat)
    @inbounds for j in 1:n, i in (lower ? (j:n) : (1:j))
        P[i, j] = _bf_copy(P[i, j], prec)
    end
    nothing
end

# The Q of `qr(A)` (2026-12-12): `lmul!(F.Q, B)` and `lmul!(F.Q', B)`, and so `F \ b`, `F.Q * B`, `F.Q' * B` and
# `Matrix(F.Q)`, with dense strided factors and B of MultiFloat or BigFloat elements, apply the Householder reflectors as
# LinearAlgebra's generic loop does, with the columns of B split over the threads. MultiFloat: the same operations in
# the same order, so the same bits as the generic loop. BigFloat: in-place MPFR operations (the inner products with fma)
# on new element objects at the current `precision(BigFloat)`, as the generic loop's results (B's old elements, possibly
# shared elsewhere, are not changed); the generic loop allocates a BigFloat per operation (`qr(A) \ b`, BigFloat 212,
# n = 1000: 0.86 s of the 1.40 s). `set_matmul!(:generic)` restores the generic loop.
const _HPPackedQ{T} = LinearAlgebra.QRPackedQ{T,<:StridedMatrix{T}}

function LinearAlgebra.lmul!(Q::_HPPackedQ{T}, B::StridedVecOrMat{T}) where {T<:Union{_HPReal,WideFloat}}
    _MATMUL[] === :generic && return (_generic(LinearAlgebra.lmul!, Tuple{LinearAlgebra.QRPackedQ,AbstractVecOrMat}, Q, B); B)
    _qr_reflect!(B, Q.factors, Q.τ, false)
end

function LinearAlgebra.lmul!(aQ::LinearAlgebra.AdjointQ{T,<:_HPPackedQ{T}}, B::StridedVecOrMat{T}) where {T<:Union{_HPReal,WideFloat}}
    _MATMUL[] === :generic && return (_generic(LinearAlgebra.lmul!, Tuple{LinearAlgebra.AdjointQ{<:Any,<:LinearAlgebra.QRPackedQ},AbstractVecOrMat}, aQ, B); B)
    _qr_reflect!(B, aQ.Q.factors, aQ.Q.τ, true)
end

# With at least this many columns in B, the reflectors are applied in blocks (`qr_mulQ!`, Ozaki products), with the
# triangular factors T rebuilt from τ and V (`_qr_t_from_tau`; `QR` keeps only τ); fewer columns go one reflector at a
# time. Measured (Apple M6, 8 threads, n = 1000, BigFloat 500; benchmark/factor/linalg_qr_q.jl, 2026-12-12): blocks are
# faster from about 128 columns for Float64x2 (64: 0.034 against 0.046 s, 256: 0.13 against 0.068 s) and from 16–32 for
# Float64x4 and BigFloat 212 (32: 0.10 against 0.058 s, 0.058 against 0.039 s; 1000 columns, as `Matrix(F.Q)`: x4 2.9
# against 0.23 s). `_QR_BLOCK_COLS[] > 0` overrides the choice by type (benchmarks, tests).
const _QR_BLOCK_COLS = Ref(0)
_qr_block_cols(::Type{T}) where {T} = T <: MultiFloat{Float64,2} ? 128 : T <: MultiFloat{Float64,3} ? 64 : 32

"""
T (nb × min(m, n), the layout of `qr_ozaki!`) for the reflectors below the diagonal of F and their τ: per block of nb
columns one product S = V_bᵀ V_b, then T_b from S and τ by halves as `_geqrt3!` forms its T12 = −T1 (V1ᵀ V2) T2.
"""
function _qr_t_from_tau(F::AbstractMatrix{T}, τ::AbstractVector{T}, nb::Int) where {T}
    m, n = size(F); k = min(m, n)
    Tm = _zeros_like(F, min(nb, k), k)
    z, o = _zero_one(F)
    for k1 in 1:nb:k
        k2 = min(k1 + nb - 1, k); w = k2 - k1 + 1
        P = view(F, k1:m, k1:k2)
        S = _zeros_like(F, w, w)
        _gemm!(S, _QrVc(P, z, o), _QrVr(P, z, o))
        _qr_tfill!(view(Tm, 1:w, k1:k2), S, τ, k1 - 1)
    end
    Tm
end

function _qr_tfill!(Tb::AbstractMatrix{T}, S::AbstractMatrix{T}, τ::AbstractVector{T}, off::Int) where {T}
    w = size(Tb, 1)
    if w == 1
        Tb[1, 1] = T === BigFloat ? _bf_copy(τ[off+1], _prec(Tb)) : τ[off+1]
        return nothing
    end
    h = w ÷ 2
    _qr_tfill!(view(Tb, 1:h, 1:h), view(S, 1:h, 1:h), τ, off)
    _qr_tfill!(view(Tb, h+1:w, h+1:w), view(S, h+1:w, h+1:w), τ, off + h)
    _qr_t12!(Tb, view(S, 1:h, h+1:w))
end

"B ← H_k⋯H_1 B (adj) or H_1⋯H_k B, H_j = I − τ_j v_j v_jᵀ with v_j below the diagonal of F (v_j[j] = 1)."
function _qr_reflect!(B::StridedVecOrMat{T}, F::AbstractMatrix{T}, τ::AbstractVector{T}, adj::Bool) where {T}
    m, n = size(F)
    size(B, 1) == m || throw(DimensionMismatch(lazy"matrix A has dimensions ($m,$n) but B has dimensions $(size(B))"))
    T === BigFloat && _ldiv_fresh!(B)
    Bm = B isa AbstractVector ? reshape(B, :, 1) : B
    k = min(m, n); ks = adj ? (1:k) : (k:-1:1)
    nc = size(Bm, 2)
    if nc >= (_QR_BLOCK_COLS[] > 0 ? _QR_BLOCK_COLS[] : _qr_block_cols(T)) && k >= 2   # block reflectors (T from τ)
        _bf_inside(() -> _late(_qr_reflect_blocks!, Bm, F, τ, adj))
        return B
    end
    f = cols -> _qr_reflect_cols!(Bm, F, τ, ks, cols)
    _nthreads() == 1 || nc == 1 || m * k * nc < _MIN_WORK ? f(1:nc) : _foreach_chunk(f, 1:nc)
    B
end

_qr_reflect_blocks!(B, F, τ, adj::Bool) = qr_mulQ!(B, F, _qr_t_from_tau(F, τ, _qr_nb(min(size(F)...))); trans=adj)

function _qr_reflect_cols!(B::AbstractMatrix{T}, F, τ, ks, cols) where {T}
    m = size(F, 1)
    @inbounds for j in cols, k in ks
        s = B[k, j]
        for i in k+1:m
            s += F[i, k] * B[i, j]
        end
        s = τ[k] * s
        B[k, j] -= s
        for i in k+1:m
            B[i, j] -= F[i, k] * s
        end
    end
    nothing
end

function _qr_reflect_cols!(B::AbstractMatrix{BigFloat}, F, τ, ks, cols)
    m = size(F, 1); p = precision(BigFloat)
    s = BigFloat(; precision=p); t = BigFloat(; precision=p)
    @inbounds for j in cols, k in ks
        mpfr_set!(s, B[k, j])
        for i in k+1:m
            mpfr_fma!(s, F[i, k], B[i, j], s)
        end
        mpfr_mul!(s, τ[k], s)
        mpfr_sub!(B[k, j], B[k, j], s)
        mpfr_neg!(t, s)
        for i in k+1:m
            mpfr_fma!(B[i, j], F[i, k], t, B[i, j])
        end
    end
    nothing
end

_trsolve!(B, A::UpperTriangular) = trsm_upper!(B, parent(A))
_trsolve!(B, A::UnitLowerTriangular) = trsm_lower_unit!(B, parent(A))
_trsolve!(B, A::LowerTriangular) = trsm_lower_ozaki!(B, parent(A))
_trsolve!(B, A::UnitUpperTriangular) = _trsm_upper_unit!(B, parent(A))

"B ← U⁻¹ B for unit upper triangular U (the diagonal and lower triangle are not read); recursive like `trsm_upper!`."
function _trsm_upper_unit!(B::AbstractMatrix{T}, U::AbstractMatrix{T}; leaf::Int=_TRSM_LEAF[]) where {T}
    n = size(U, 1)
    n == 0 && return B
    _wide_tri(B) && (_trsm_rec!(view(B, n:-1:1, :), _Triangle(U, true, true), 1, n, _WIDE_LEAF[]); return B)
    if n <= leaf
        f = cols -> _bwd_upper_unit!(B, U, cols)
        _nthreads() == 1 || n * n * size(B, 2) < _MIN_WORK ? f(axes(B, 2)) : _foreach_chunk(f, axes(B, 2))
        return B
    end
    h = n ÷ 2
    B1 = view(B, 1:h, :); B2 = view(B, h+1:n, :)
    _trsm_upper_unit!(B2, view(U, h+1:n, h+1:n); leaf)
    _gemm!(B1, view(U, 1:h, h+1:n), B2; sub=true)
    _trsm_upper_unit!(B1, view(U, 1:h, 1:h); leaf)
    B
end

function _bwd_upper_unit!(B::AbstractMatrix, U, cols)
    n = size(U, 1)
    @inbounds for j in cols, k in n:-1:1
        b = B[k, j]
        for i in 1:k-1; B[i, j] -= U[i, k] * b; end
    end
end

function _bwd_upper_unit!(B::AbstractMatrix{BigFloat}, U::AbstractMatrix{BigFloat}, cols)
    n = size(U, 1); nb = BigFloat(; precision=_prec(B))
    @inbounds for j in cols, k in n:-1:1
        mpfr_neg!(nb, B[k, j])
        for i in 1:k-1; y = B[i, j]; mpfr_fma!(y, U[i, k], nb, y); end
    end
end

# Transposed triangles, and triangles on the right side: solved with a copy of the triangle, which costs little beside the solve. (Complex
# triangles: eigen/complex.jl.)
const _Transposed{T} = LinearAlgebra.AdjOrTrans{T,<:StridedMatrix{T}}
const _HPTransTri{T} = Union{UpperTriangular{T,<:_Transposed{T}},LowerTriangular{T,<:_Transposed{T}},UnitUpperTriangular{T,<:_Transposed{T}},UnitLowerTriangular{T,<:_Transposed{T}}}
const _HPAnyTri{T} = Union{_HPTri{T},_HPTransTri{T}}
"The triangle A, or its transpose, in a new dense matrix; what the other half of its storage has is not read (it may be undefined)."
function _dense_tri(A::AbstractMatrix{T}, flip::Bool=false) where {T}
    n = size(A, 1); F = zeros(T, n, n); up = A isa Union{UpperTriangular,UnitUpperTriangular}
    @inbounds for j in 1:n, i in (up ? (1:j) : (j:n)); flip ? (F[j, i] = A[i, j]) : (F[i, j] = A[i, j]); end
    unit = A isa Union{UnitUpperTriangular,UnitLowerTriangular}
    up ⊻ flip ? (unit ? UnitUpperTriangular(F) : UpperTriangular(F)) : (unit ? UnitLowerTriangular(F) : LowerTriangular(F))
end
function LinearAlgebra.ldiv!(A::_HPTransTri{T}, B::StridedVecOrMat{T}) where {T<:_HPAnyReal}
    _MATMUL[] === :generic && return (_generic(LinearAlgebra.ldiv!, Tuple{LinearAlgebra.UpperOrLowerTriangular,AbstractVecOrMat}, A, B); B)
    ldiv!(_dense_tri(A), B)
end
function _ldiv_to!(C, A, B)
    size(C) == size(B) || throw(DimensionMismatch(lazy"C has size $(size(C)), B has size $(size(B))"))
    C === B || copyto!(C, B)
    ldiv!(A, C)
end
LinearAlgebra.ldiv!(C::StridedVecOrMat{T}, A::_HPTransTri{T}, B::StridedVecOrMat{T}) where {T<:_HPAnyReal} = _ldiv_to!(C, A, B)
LinearAlgebra.ldiv!(C::StridedVecOrMat{Complex{T}}, A::_HPAnyTri{Complex{T}}, B::StridedVecOrMat{Complex{T}}) where {T<:_HPAnyReal} = _ldiv_to!(C, A, B)
function _tri_rdiv!(B, A)
    _MATMUL[] === :generic && return (_generic(LinearAlgebra.rdiv!, Tuple{AbstractMatrix,LinearAlgebra.UpperOrLowerTriangular}, B, A); B)
    size(B, 2) == size(A, 1) || throw(DimensionMismatch(lazy"B has $(size(B, 2)) columns, A has size $(size(A))"))
    permutedims!(B, ldiv!(_dense_tri(A, true), permutedims(B)), (2, 1))
end
for T in (:T, :(Complex{T}))
    @eval LinearAlgebra.rdiv!(B::StridedMatrix{$T}, A::_HPAnyTri{$T}) where {T<:_HPAnyReal} = _tri_rdiv!(B, A)
    @eval Base.:/(B::StridedMatrix{$T}, A::_HPAnyTri{$T}) where {T<:_HPAnyReal} = _tri_rdiv!(copy(B), A)
end
