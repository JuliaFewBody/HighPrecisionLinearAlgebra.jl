# Cholesky factorizations that overwrite the lower triangle: serial-kernel `chol_lower!` (threaded over columns),
# `chol_lower_persist!` (persistent tasks and a barrier, bit-identical), and the blocked right-looking
# `chol_lower_ozaki!` whose trailing updates are Ozaki products (products/syrk.jl).

"Overwrite the lower triangle of A with its Cholesky factor (right-looking). Return false if A is not positive definite."
function chol_lower!(A::AbstractMatrix{T}) where {T}
    M = size(A, 1)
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
    M = size(A, 1)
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
    chol_lower_ozaki!(A; nb, leaf=16, ozmin=16, blas_threads, scheme=:auto, wc=128, done=0, split=0) -> Bool

Right-looking blocked Cholesky that overwrites the lower triangle with L (same contract as `chol_lower!`).
The trailing update A[lo:M, lo:M] −= L_p L_pᵀ is done with dgemms: `scheme=:crt` (default for BigFloat and MultiFloat) uses
residues modulo primes and the Chinese remainder theorem (crt.jl); `:slice` uses integer slices.
Each panel of width nb is split recursively; inner updates of width ≥ ozmin also use dgemms, narrower ones run in
extended precision in parallel row blocks. Only the leaf diagonal blocks (width leaf) are serial.
`wc` is the number of columns per residue update (the result does not depend on it).

Restart (`done = m`): if the leading m×m block holds the factor of A's leading m×m block (computed with the same nb,
leaf, ozmin) and rows m+1:M are untouched, only the rest is factored; the work is ∝ M³ − m³. The result is
bit-identical to `chol_lower_ozaki!(A; split=m)` on the whole matrix (panels do not cross column m).
"""
function chol_lower_ozaki!(A::AbstractMatrix{T}; nb::Union{Nothing,Int}=nothing, leaf::Int=16, ozmin::Int=16,
                           blas_threads::Int=_oz_blas_threads(), scheme::Symbol=:auto, wc::Int=128,
                           done::Int=0, split::Int=0) where {T}
    M = size(A, 1)
    0 <= done <= M || throw(ArgumentError("done must be in 0:M"))
    done == M && return true
    brk = max(done, split)
    crt = scheme === :crt || (scheme === :auto && (T === BigFloat || T <: MultiFloat))
    nb = max(1, min(something(nb, crt ? 256 : 128), M))
    ws = crt ? _CrtWS(_nbits(A), nb, M; wc=wc) : _OzWS(_nbits(A), nb, M)
    try
        _with_blas_threads(crt ? 1 : blas_threads) do         # the residue scheme runs one dgemm per prime in Julia tasks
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
                k2 < M && _ozaki_syrk!(A, k2 + 1, M - k2, k1:k2, ws; rlo=max(k2 + 1, done + 1))
                k1 = k2 + 1
            end
            true
        end
    finally
        _free!(ws)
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
