# Symmetric matrix operations: y = A x (`symv!`), H − σS (`shifted_lower!`), low-rank updates, diagonal scaling,
# and Xᵀ H X (`xtHx_mt`).

"y = A x for symmetric A (rows in parallel)."
function symv!(y, A, x)
    _bf_outer(y) && return _bf_entry(() -> symv!(y, A, x), y)
    M = LinearAlgebra.checksquare(A)
    length(x) == M == length(y) || throw(DimensionMismatch("y has length $(length(y)), A is $M × $M, x has length $(length(x))"))
    if Threads.nthreads() == 1 || M * M < _MIN_WORK
        for i in 1:M; y[i] = _row_dot(A, x, i, M); end
    else
        Threads.@threads for i in 1:M; y[i] = _row_dot(A, x, i, M); end
    end
    _after_pass!(A)
    y
end

@inline function _row_dot(A, x, i, M)
    s = zero(eltype(x))
    @inbounds for k in 1:M; s += A[i, k] * x[k]; end
    s
end

@inline function _row_dot(A::AbstractMatrix{BigFloat}, x::AbstractVector{BigFloat}, i, M)
    s = BigFloat(0; precision=_prec(A))
    @inbounds for k in 1:M; mpfr_fma!(s, _el(A, i, k), x[k], s); end
    s
end

"""
    symv!(y, A::SymPacked, x) -> y

y = A x reading the packed lower triangle once, column by column. The columns are split into 64 blocks of equal work;
block b accumulates z_b[i] = Σ_{k ∈ b} A[i,k] x_k and y_i = Σ_b z_b[i] in a fixed order, so the result does not
depend on the number of threads. A dense symmetric `Matrix{BigFloat}` takes the same path (bit-identical).
A matrix on disk is read ahead in the order of the blocks by one reader (stream.jl).
"""
function symv!(y::AbstractVector{BigFloat}, A::Union{SymPacked,Matrix{BigFloat}}, x::AbstractVector{BigFloat})
    _bf_outer(y) && return _bf_entry(() -> symv!(y, A, x), y)
    M = LinearAlgebra.checksquare(A); p = _prec(A)
    length(x) == M == length(y) || throw(DimensionMismatch("y has length $(length(y)), A is $M × $M, x has length $(length(x))"))
    nb = min(_SYMV_NBLK, M)
    cuts = [_wsplit(1, M, M, nb, b) for b in 1:nb]
    parts = [PackedMatrix(c2 < c1 ? 0 : M - c1 + 1, c2 < c1 ? 0 : 1; precision=p, malloc=true) for (c1, c2) in cuts]
    pf = _prefetch(A, [c1:c2 for (c1, c2) in cuts])
    try
        next = Threads.Atomic{Int}(1)
        GC.@preserve A x parts @sync for _ in 1:min(Threads.nthreads(), nb)
            Threads.@spawn while (b = Threads.atomic_add!(next, 1)) <= nb
                c1, c2 = cuts[b]
                _await(pf, b)
                c2 < c1 || _symv_cols!(parts[b], A, x, c1, c2, p)
                _used!(pf)
            end
        end
        _finish(pf)
        GC.@preserve parts _foreach_chunk(1:M) do rows
            for i in rows
                acc = BigFloat(0; precision=p)
                for b in 1:nb
                    c1, c2 = cuts[b]
                    (c2 >= c1 && c1 <= i) && mpfr_add!(acc, acc, _el(parts[b], i - c1 + 1, 1))
                end
                y[i] = acc
            end
        end
    finally
        foreach(free!, parts)
    end
    _after_pass!(A)
    y
end

const _SYMV_NBLK = 64

# z[i − c1 + 1] = Σ_{k ∈ c1:c2} A[i,k] x_k. A safepoint per column lets a GC started by another thread proceed.
function _symv_cols!(z, A, x, c1, c2, p)
    M = size(A, 1)
    s = BigFloat(0; precision=p)
    @inbounds for j in c1:c2
        GC.safepoint()
        xj = x[j]
        mpfr_mul!(s, _el(A, j, j), xj)
        for i in j+1:M
            a = _el(A, i, j); zi = _el(z, i - c1 + 1, 1)
            mpfr_fma!(zi, a, xj, zi)                       # row i, term k = j
            mpfr_fma!(s, a, x[i], s)                       # row j, term k = i
        end
        zj = _el(z, j - c1 + 1, 1); mpfr_add!(zj, zj, s)
    end
    z
end

"Write H − σS into A (all SymPacked; A's storage is reused). No allocation, columns in parallel."
function shifted_lower!(A::SymPacked, H::SymPacked, S::SymPacked, σ::BigFloat)
    M = H.M
    (A.M == M == S.M && A.prec == H.prec) || throw(DimensionMismatch("size or precision differs: A $(A.M), H $M, S $(S.M)"))
    if !(spilled(H) || spilled(S) || spilled(A))
        GC.@preserve H S A _foreach_tri_cols(M) do cols
            for j in cols, i in j:M
                a = _el(A, i, j)
                mpfr_mul!(a, σ, _el(S, i, j)); mpfr_sub!(a, _el(H, i, j), a)
            end
        end
    else                                           # on disk: discard A's old contents, read H and S ahead in order
        A !== H && A !== S && _discard!(A)
        nt = Threads.nthreads(); nb = nt == 1 ? 1 : 4nt
        cuts = [_wsplit(1, M, M, nb, b) for b in 1:nb]
        pf = _prefetch((H, S), [c1:c2 for (c1, c2) in cuts])
        next = Threads.Atomic{Int}(1)
        GC.@preserve H S A @sync for _ in 1:min(nt, nb)
            Threads.@spawn while (b = Threads.atomic_add!(next, 1)) <= nb
                c1, c2 = cuts[b]
                _await(pf, b)
                for j in c1:c2, i in j:M
                    a = _el(A, i, j)
                    mpfr_mul!(a, σ, _el(S, i, j)); mpfr_sub!(a, _el(H, i, j), a)
                end
                _used!(pf)
            end
        end
        _finish(pf)
    end
    _after_pass!(H); _after_pass!(S)
    A
end

shifted_lower(H::SymPacked, S::SymPacked, σ::BigFloat) = shifted_lower!(SymPacked(H.M; precision=H.prec), H, S, σ)

"Scale H and S in place by D = diag(S)^{-1/2} (H_ij ← D_i H_ij D_j). Return D."
function diagonal_scale!(H::SymPacked, S::SymPacked)
    M = S.M
    H.M == M || throw(DimensionMismatch("H is $(H.M) × $(H.M), S is $M × $M"))
    D = [inv(sqrt(S[i, i])) for i in 1:M]
    GC.@preserve H S _foreach_tri_cols(M) do cols
        for j in cols, i in j:M, P in (S, H)
            x = _el(P, i, j); mpfr_mul!(x, D[i], x); mpfr_mul!(x, x, D[j])
        end
    end
    _after_pass!(H); _after_pass!(S)
    D
end

"Lower triangle of H − σS (upper triangle zero), columns in parallel."
shifted_lower(H::AbstractMatrix{T}, S::AbstractMatrix{T}, σ::T) where {T} = shifted_lower!(zeros(T, size(H)...), H, S, σ)

"""
Write the lower triangle of H − σS into A (the upper triangle is untouched). BigFloat: at the precision of H's elements,
whatever `precision(BigFloat)` is (since 2026-12-12).
"""
function shifted_lower!(A::AbstractMatrix{T}, H::AbstractMatrix{T}, S::AbstractMatrix{T}, σ::T) where {T}
    T === BigFloat && !isempty(H) && _prec(H) != precision(BigFloat) && return _at_prec(() -> shifted_lower!(A, H, S, σ), H)
    M = LinearAlgebra.checksquare(H)
    size(S) == (M, M) && size(A) == (M, M) || throw(DimensionMismatch("A is $(size(A)), H is $M × $M, S is $(size(S))"))
    _foreach_tri_cols(M) do cols
        @inbounds for j in cols, i in j:M
            A[i, j] = H[i, j] - σ * S[i, j]
        end
    end
    A
end

"""
    add_lowrank_lower!(A, V, c) -> A

Add c·V Vᵀ (V is M×k) to the lower triangle of A. Used to lift converged lower states in inverse iteration (`lift`).
"""
function add_lowrank_lower!(A::AbstractMatrix{T}, V::AbstractMatrix{T}, c) where {T}
    _bf_outer(A) && return _bf_entry(() -> add_lowrank_lower!(A, V, c), A)
    M, k = size(V)
    size(A) == (M, M) || throw(DimensionMismatch("A is $(size(A)), V has $M rows"))
    W = V .* T(c)
    _foreach_tri_cols(M) do cols
        @inbounds for j in cols, i in j:M
            s = A[i, j]
            for m in 1:k; s += W[i, m] * V[j, m]; end
            A[i, j] = s
        end
    end
    A
end

function add_lowrank_lower!(A::Union{SymPacked,AbstractMatrix{BigFloat}}, V::AbstractMatrix{BigFloat}, c)
    !(A isa SymPacked) && _bf_outer(A) && return _bf_entry(() -> add_lowrank_lower!(A, V, c), A)
    M, k = size(V); p = _prec(V)
    size(A) == (M, M) || throw(DimensionMismatch("A is $(size(A)), V has $M rows"))
    W = [BigFloat(V[i, m] * c; precision=p) for i in 1:M, m in 1:k]
    GC.@preserve A V W _foreach_tri_cols(M) do cols
        @inbounds for j in cols, i in j:M
            a = _el(A, i, j)
            for m in 1:k; mpfr_fma!(a, W[i, m], V[j, m], a); end
        end
    end
    A
end

"""
    xtHx_mt(X, H) -> X' * H * X

Computed as (XᵀH)X like Julia's three-argument `*`, threaded over output columns with the inner sums in increasing
order (bit-identical to `X' * H * X` for generic element types).
"""
function xtHx_mt(X::AbstractMatrix{T}, H::AbstractMatrix{T}) where {T}
    M, K = size(X)
    size(H) == (M, M) || throw(DimensionMismatch("H must be $(M)×$(M)"))
    Hf = H isa Symmetric ? Matrix(H) : H
    W = Matrix{T}(undef, K, M)                       # W = Xᵀ H
    _par_cols(j -> _dotcols!(W, X, Hf, j, true), M, K * M)
    A = Matrix{T}(undef, K, K)                       # A = W X
    _par_cols(j -> _dotcols!(A, W, X, j, false), K, K * K)
    A
end

# C[i, j] = Σ_k P[k, i] Q[k, j] (tP) or Σ_k P[i, k] Q[k, j], k increasing
function _dotcols!(C, P, Q, j, tP)
    T = eltype(C)
    @inbounds for i in axes(C, 1)
        s = zero(T)
        for k in axes(Q, 1); s += (tP ? P[k, i] : P[i, k]) * Q[k, j]; end
        C[i, j] = s
    end
end

function _par_cols(f, n, work)
    if Threads.nthreads() == 1 || work < 10_000
        foreach(f, 1:n)
    else
        Threads.@threads for j in 1:n; f(j); end
    end
end
