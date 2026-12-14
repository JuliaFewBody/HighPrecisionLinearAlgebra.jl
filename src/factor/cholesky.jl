# Cholesky factorizations that overwrite the lower triangle: serial-kernel `chol_lower!` (threaded over columns),
# `chol_lower_persist!` (persistent tasks and a barrier, bit-identical), and the blocked right-looking
# `chol_lower_ozaki!` whose trailing updates are Ozaki products (products/syrk.jl).

"Overwrite the lower triangle of A with its Cholesky factor (right-looking). Return false if A is not positive definite."
function chol_lower!(A::AbstractMatrix{T}) where {T}
    _bf_outer(A) && return _bf_entry(() -> chol_lower!(A), A)
    M = LinearAlgebra.checksquare(A)
    @inbounds for k in 1:M
        _chol_pivot!(A, k, M) || return false
        if Threads.nthreads() == 1 || (M - k)^2 < _MIN_WORK
            for j in k+1:M; _chol_upd!(A, j, k, M); end
        else
            Threads.@threads for j in k+1:M; _chol_upd!(A, j, k, M); end
        end
    end
    true
end

@inline function _chol_upd!(A, j, k, M)
    @inbounds begin
        ajk = A[j, k]
        for i in j:M; A[i, j] -= A[i, k] * ajk; end
    end
end

@inline function _chol_upd!(A::AbstractMatrix{BigFloat}, j, k, M)
    @inbounds begin
        njk = BigFloat(; precision=_prec(A)); mpfr_neg!(njk, _el(A, j, k))
        for i in j:M
            aij = _el(A, i, j); mpfr_fma!(aij, _el(A, i, k), njk, aij)
        end
    end
end

"Take the square root of the pivot of column k and divide the column below it. Return false if the pivot is not positive."
@inline function _chol_pivot!(A::AbstractMatrix, k::Int, M::Int)
    @inbounds begin
        d = A[k, k]
        d > 0 || return false
        s = sqrt(d); A[k, k] = s; si = inv(s)
        for i in k+1:M; A[i, k] *= si; end
    end
    true
end

@inline function _chol_pivot!(A::AbstractMatrix{BigFloat}, k::Int, M::Int)
    @inbounds begin
        d = _el(A, k, k)
        _sgn(d) > 0 || return false
        mpfr_sqrt!(d, d)
        for i in k+1:M; aik = _el(A, i, k); mpfr_div!(aik, aik, d); end
    end
    true
end

"""
    chol_lower_persist!(A; nt=Threads.nthreads(), spinlimit=4096) -> Bool

Same result as `chol_lower!` (bit-identical) using persistent tasks and a barrier.
"""
function chol_lower_persist!(A::AbstractMatrix{T}; nt::Int=Threads.nthreads(), spinlimit::Int=4096) where {T}
    _bf_outer(A) && return _bf_entry(() -> chol_lower_persist!(A; nt, spinlimit), A)
    M = LinearAlgebra.checksquare(A)
    nt = clamp(nt, 1, Threads.nthreads())
    nt == 1 && return chol_lower!(A)
    bar = _Barrier(nt); bad = Threads.Atomic{Bool}(false)
    @sync for t in 1:nt
        Threads.@spawn _persist_worker!(A, M, t, nt, bar, bad, spinlimit)
    end
    !bad[]
end

function _persist_worker!(A::AbstractMatrix, M::Int, t::Int, nt::Int, bar::_Barrier, bad, spinlimit::Int)
    for k in 1:M
        t == 1 && (_chol_pivot!(A, k, M) || (bad[] = true))
        _bwait(bar, spinlimit)
        bad[] && return
        m = M - k
        if m > 0
            if m * m < _MIN_WORK
                t == 1 && for j in k+1:M; _chol_upd!(A, j, k, M); end
            else
                a, b = _wsplit(k + 1, M, M, nt, t)
                for j in a:b; _chol_upd!(A, j, k, M); end
            end
        end
        _bwait(bar, spinlimit)
    end
end

"""
After a failed Cholesky factorization of P (lower): the first column whose diagonal entry is not positive and finite
(n if none), the `info` of `PosDefException`. The generic method gives the first column whose leading minor fails,
which can be earlier.
"""
function _chol_info(P::AbstractMatrix)
    n = size(P, 1)
    for j in 1:n
        x = P[j, j]
        (x > 0 && isfinite(x)) || return j
    end
    n
end

"""
Whether the lower triangle of A in rows r0:M is finite (`_isfin`). The Ozaki Cholesky entries check this first: the
residue products treat NaN and ±Inf as 0 (review 2026-12-12 14:28, #1: `chol_lower_ozaki!` returned true with NaN in L).
"""
_lower_allfinite(A::AbstractMatrix, r0::Int=1) = _lower_code(A, r0) == 0

"""
The largest `_fincode` in the lower triangle of A, rows r0:M of columns j1:j2: 0 all usable by the residue products,
1 a NaN or ±Inf, 2 (BigFloat) a finite element with an exponent beyond ±2^40.
"""
function _lower_code(A::AbstractMatrix, r0::Int=1, j1::Int=1, j2::Int=size(A, 1))
    M = size(A, 1)
    col(j) = maximum(i -> _fincode(_el(A, i, j)), max(j, r0):M; init=0)
    (Threads.nthreads() == 1 || M < 256) && return maximum(col, j1:j2; init=0)
    c = Threads.Atomic{Int}(0)
    Threads.@threads for j in j1:j2
        c[] < 2 && Threads.atomic_max!(c, col(j))
    end
    c[]
end

# The Ozaki Cholesky entries: NaN or ±Inf (1) fail like the plain algorithm; a finite element with an exponent beyond
# ±2^40 (2) cannot be held by the residue products: the plain algorithm when nothing is factored yet, else an error.
_chol_bad(A, code::Int, done::Int) =
    done == 0 ? chol_lower!(A) : code == 1 ? false :
    throw(ArgumentError("an element of the lower triangle has a BigFloat exponent beyond ±2^40, which the residue " *
                        "products cannot hold; factor from done = 0 (the plain chol_lower! is used then)"))

"""
    chol_lower_ozaki!(A; nb=256, leaf=16, ozmin=16, wc=128, done=0, split=0) -> Bool

Right-looking blocked Cholesky that overwrites the lower triangle with L (same contract as `chol_lower!`).
For BigFloat and MultiFloat the trailing update A[lo:M, lo:M] −= L_p L_pᵀ is a residue product (one dgemm per prime,
Chinese remainder reconstruction); other element types use the same blocking with extended-precision updates.
Each panel of width nb is split recursively; inner updates of width ≥ ozmin also use dgemms, narrower ones run in
extended precision in parallel row blocks. Only the leaf diagonal blocks (width leaf) are serial.
`wc` is the number of columns per residue update (the result does not depend on it).

Restart (`done = m`): if the leading m×m block holds the factor of A's leading m×m block (computed with the same nb,
leaf, ozmin) and rows m+1:M are untouched, only the rest is factored; the work is ∝ M³ − m³. The result is
bit-identical to `chol_lower_ozaki!(A; split=m)` on the whole matrix (panels do not cross column m).
A lower triangle with NaN or ±Inf (the residue products would read them as 0 and return true with NaN left in L,
review 2026-12-12 #1): the plain `chol_lower!` when `done = 0`, else false. A finite BigFloat element with an exponent
beyond ±2^40: the plain `chol_lower!` when `done = 0`, else an ArgumentError (before 12-12 18:00: false).
"""
function chol_lower_ozaki!(A::AbstractMatrix{T}; nb::Int=256, leaf::Int=16, ozmin::Int=16, wc::Int=128,
                           done::Int=0, split::Int=0) where {T}
    _bf_outer(A) && return _bf_entry(() -> chol_lower_ozaki!(A; nb, leaf, ozmin, wc, done, split), A)
    M = LinearAlgebra.checksquare(A)
    0 <= done <= M || throw(ArgumentError("done must be in 0:M"))
    leaf >= 1 || throw(ArgumentError("leaf = $leaf must be positive"))
    done == M && return true
    (c = _lower_code(A, done + 1)) == 0 || return _chol_bad(A, c, done)
    brk = max(done, split)
    nb = max(1, min(nb, M))
    ws = T === BigFloat || T <: MultiFloat ? _CrtWS(_nbits(A), nb, M; wc=wc) : nothing
    try
        _with_blas_threads(1) do                  # Ozaki scheme II runs one dgemm per prime in Julia tasks
            k1 = 1
            while k1 <= M
                k2 = min(k1 + nb - 1, M)
                k1 <= brk < k2 && (k2 = brk)
                if k2 <= done                      # factored columns: rows done+1:M only
                    _chol_panel_rows!(A, k1, k2, M, done + 1; leaf, ws, ozmin); ok = true
                else
                    ok = _chol_panel!(A, k1, k2, M; leaf, ws, ozmin)
                end
                ok || return false
                k2 < M && ws !== nothing && _ozaki_syrk!(A, k2 + 1, M - k2, k1:k2, ws; rlo=max(k2 + 1, done + 1))
                k2 < M && ws === nothing && _par_rows(rows -> _panel_upd!(A, rows, k2+1, M, k1, k2), max(k2 + 1, done + 1):M, (M - k2) * (k2 - k1 + 1))
                k1 = k2 + 1
            end
            true
        end
    finally
        ws === nothing || _free!(ws)
    end
end

"""
Factor panel k1:k2. A leaf (width ≤ leaf) is done right-looking on its diagonal block and in parallel row blocks
below it. A wider panel is split in half: factor the left half, subtract it from the right half (dgemm if wide
enough), factor the right half.
"""
function _chol_panel!(A::AbstractMatrix{T}, k1::Int, k2::Int, M::Int; leaf::Int=16, ws=nothing, ozmin::Int=16) where {T}
    if k2 - k1 + 1 > leaf
        m = (k1 + k2) ÷ 2
        _chol_panel!(A, k1, m, M; leaf, ws, ozmin) || return false
        if ws !== nothing && m - k1 + 1 >= ozmin
            _ozaki_syrk!(A, m + 1, k2 - m, k1:m, ws)
        else
            _par_rows(rows -> _panel_upd!(A, rows, m+1, k2, k1, m), m+1:M, (k2 - m) * (m - k1 + 1))
        end
        return _chol_panel!(A, m+1, k2, M; leaf, ws, ozmin)
    end
    @inbounds for k in k1:k2
        _chol_pivot!(A, k, k2) || return false
        for j in k+1:k2; _chol_upd!(A, j, k, k2); end
    end
    k2 < M && _par_rows(rows -> _panel_rows!(A, rows, k1, k2), k2+1:M, (k2 - k1 + 1)^2)
    true
end

"Rows rlo:M of an already factored panel k1:k2 (same recursion and operations as `_chol_panel!`, rows < rlo untouched)."
function _chol_panel_rows!(A::AbstractMatrix{T}, k1::Int, k2::Int, M::Int, rlo::Int; leaf::Int=16, ws=nothing, ozmin::Int=16) where {T}
    rlo > M && return nothing
    if k2 - k1 + 1 > leaf
        m = (k1 + k2) ÷ 2
        _chol_panel_rows!(A, k1, m, M, rlo; leaf, ws, ozmin)
        if ws !== nothing && m - k1 + 1 >= ozmin
            _ozaki_syrk!(A, m + 1, k2 - m, k1:m, ws; rlo=rlo)
        else
            _par_rows(rows -> _panel_upd!(A, rows, m+1, k2, k1, m), rlo:M, (k2 - m) * (m - k1 + 1))
        end
        return _chol_panel_rows!(A, m+1, k2, M, rlo; leaf, ws, ozmin)
    end
    _par_rows(rows -> _panel_rows!(A, rows, k1, k2), rlo:M, (k2 - k1 + 1)^2)
    nothing
end

# Subtract columns p1:p2 from columns c1:c2 (rows i ≥ c only).
function _panel_upd!(A::AbstractMatrix{T}, rows, c1, c2, p1, p2) where {T}
    @inbounds for c in c1:c2, p in p1:p2
        acp = A[c, p]
        for i in max(c, first(rows)):last(rows); A[i, c] -= A[i, p] * acp; end
    end
end

function _panel_upd!(A::AbstractMatrix{BigFloat}, rows, c1, c2, p1, p2)
    ncp = BigFloat(; precision=_prec(A))
    @inbounds for c in c1:c2, p in p1:p2
        mpfr_neg!(ncp, _el(A, c, p))
        for i in max(c, first(rows)):last(rows)
            x = _el(A, i, c); mpfr_fma!(x, _el(A, i, p), ncp, x)
        end
    end
end

# For each column c: subtract columns p < c in increasing p, then divide (same per-row order as right-looking).
function _panel_rows!(A::AbstractMatrix{T}, rows, k1, k2) where {T}
    @inbounds for c in k1:k2
        for p in k1:c-1
            acp = A[c, p]
            for i in rows; A[i, c] -= A[i, p] * acp; end
        end
        ic = inv(A[c, c])
        for i in rows; A[i, c] *= ic; end
    end
end

function _panel_rows!(A::AbstractMatrix{BigFloat}, rows, k1, k2)
    ncp = BigFloat(; precision=_prec(A))
    @inbounds for c in k1:k2
        for p in k1:c-1
            mpfr_neg!(ncp, _el(A, c, p))
            for i in rows; x = _el(A, i, c); mpfr_fma!(x, _el(A, i, p), ncp, x); end
        end
        d = _el(A, c, c)
        for i in rows; x = _el(A, i, c); mpfr_div!(x, x, d); end
    end
end
