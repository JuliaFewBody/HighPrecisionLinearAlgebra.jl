# Triangular solves: L X = B (`ltri_solve!`), L Lᵀ x = b (`llt_solve!`), Lᵀ x = b (`lt_solve!`), and the blocked
# L⁻¹ Y with Ozaki products (`trsm_lower_ozaki!`). A factor on disk is read ahead in column order.

"Solve L X = B column by column, overwriting B."
function ltri_solve!(B::AbstractMatrix{T}, L::AbstractMatrix{T}) where {T}
    M, N = size(B)
    if Threads.nthreads() == 1 || M * N < _MIN_WORK
        for j in 1:N; _ltri_col!(B, L, j, M); end
    else
        Threads.@threads for j in 1:N; _ltri_col!(B, L, j, M); end
    end
    B
end

@inline function _ltri_col!(B, L, j, M)
    @inbounds for k in 1:M
        bk = B[k, j] / L[k, k]; B[k, j] = bk
        for i in k+1:M; B[i, j] -= L[i, k] * bk; end
    end
end

@inline function _ltri_col!(B::AbstractMatrix{BigFloat}, L::AbstractMatrix{BigFloat}, j, M)
    @inbounds begin
        nbk = BigFloat(; precision=_prec(B))
        for k in 1:M
            bkj = B[k, j]
            mpfr_div!(bkj, bkj, _el(L, k, k)); mpfr_neg!(nbk, bkj)
            for i in k+1:M; mpfr_fma!(B[i, j], _el(L, i, k), nbk, B[i, j]); end
        end
    end
end

"""
    llt_solve!(b, L; nb=32) -> b

Solve L Lᵀ x = b in place (L is the lower Cholesky factor; the upper triangle is not read).
Rows are processed in blocks of nb; the forward sweep updates the remaining rows in parallel and the
backward sweep computes the block's dot products in parallel. The elements of b must be distinct objects.
A factor on disk is read ahead in column order (stream.jl).
"""
function llt_solve!(b::AbstractVector{T}, L::AbstractMatrix{T}; nb::Int=32) where {T}
    M = length(b)
    par = Threads.nthreads() > 1 && M >= 2nb
    blocks = [(k1, min(k1 + nb - 1, M)) for k1 in 1:nb:M]
    isempty(blocks) && return b
    ch = _stream_chunks(L, nb); pf = ch === nothing ? nothing : _prefetch(L, ch); q = 0
    @inbounds for (k1, k2) in blocks                    # L y = b
        pf === nothing || (q = _advance!(pf, ch, q, k2, false))
        for k in k1:k2
            _divk!(b, L, k)
            k < k2 && _axpy_rows!(b, L, k+1:k2, k, k)
        end
        k2 < M || continue
        par ? _foreach_chunk(rows -> _axpy_rows!(b, L, rows, k1, k2), k2+1:M) : _axpy_rows!(b, L, k2+1:M, k1, k2)
    end
    _finish(pf)
    _after_pass!(L)
    _lt_backward!(b, L, blocks, par)                   # Lᵀ x = y
end

"""
    lt_solve!(b, L; nb=32) -> b

Solve Lᵀ x = b in place (the second half of `llt_solve!`).
"""
function lt_solve!(b::AbstractVector{T}, L::AbstractMatrix{T}; nb::Int=32) where {T}
    M = length(b)
    M == 0 && return b
    _lt_backward!(b, L, [(k1, min(k1 + nb - 1, M)) for k1 in 1:nb:M], Threads.nthreads() > 1 && M >= 2nb)
end

function _lt_backward!(b, L, blocks, par)
    M = length(b)
    ch = _stream_chunks(L, blocks[1][2] - blocks[1][1] + 1); ch === nothing || reverse!(ch)
    pf = ch === nothing ? nothing : _prefetch(L, ch); q = 0
    @inbounds for (k1, k2) in Iterators.reverse(blocks)
        pf === nothing || (q = _advance!(pf, ch, q, k1, true))
        if k2 < M
            f = cols -> (for k in cols; _dot_sub!(b, L, k, k2+1:M); end)
            par ? _foreach_chunk(f, k1:k2) : f(k1:k2)
        end
        for k in k2:-1:k1
            k < k2 && _dot_sub!(b, L, k, k+1:k2)
            _divk!(b, L, k)
        end
    end
    _finish(pf)
    _after_pass!(L)
    b
end

@inline _divk!(b, L, k) = (@inbounds b[k] = b[k] / L[k, k]; nothing)

@inline function _axpy_rows!(b, L, rows, k1, k2)         # b[i] −= Σ_k L[i,k] b[k]
    @inbounds for k in k1:k2
        bk = b[k]
        for i in rows; b[i] -= L[i, k] * bk; end
    end
end

@inline function _dot_sub!(b, L, k, r)                   # b[k] −= Σ_i L[i,k] b[i]
    s = zero(eltype(b))
    @inbounds for i in r; s += L[i, k] * b[i]; end
    @inbounds b[k] -= s
    nothing
end

@inline _divk!(b::AbstractVector{BigFloat}, L::AbstractMatrix{BigFloat}, k) = (@inbounds mpfr_div!(b[k], b[k], _el(L, k, k)); nothing)

@inline function _axpy_rows!(b::AbstractVector{BigFloat}, L::AbstractMatrix{BigFloat}, rows, k1, k2)
    t = BigFloat(; precision=precision(b[k1]))
    @inbounds for k in k1:k2
        mpfr_neg!(t, b[k])
        for i in rows; mpfr_fma!(b[i], _el(L, i, k), t, b[i]); end
    end
end

@inline function _dot_sub!(b::AbstractVector{BigFloat}, L::AbstractMatrix{BigFloat}, k, r)
    s = BigFloat(0; precision=precision(b[k]))
    @inbounds for i in r; mpfr_fma!(s, _el(L, i, k), b[i], s); end
    @inbounds mpfr_sub!(b[k], b[k], s)
    nothing
end

"""
    trsm_lower_ozaki!(Y, L; nb=128, blas_threads) -> Y

Y ← L⁻¹Y (L lower triangular) by row panels: subtract the solved panels with slice dgemms, then solve the diagonal
block in extended precision. Each solved panel is sliced once and kept.
"""
function trsm_lower_ozaki!(Y::AbstractMatrix{T}, L::AbstractMatrix{T}; nb::Int=128, blas_threads::Int=_oz_blas_threads()) where {T}
    _with_blas_threads(() -> _trsm_lower_ozaki!(Y, L, nb), blas_threads)
end

function _trsm_lower_ozaki!(Y::AbstractMatrix{T}, L::AbstractMatrix{T}, nb::Int) where {T}
    M, N = size(Y)
    β, NS = oz_params(_nbits(L), nb)
    npan = cld(M, nb)
    RY = Vector{Matrix{Float64}}(undef, npan)
    eY = [zeros(Int, N) for _ in 1:npan]
    FL = zeros(NS * nb, nb)
    G = [zeros(nb, N) for _ in 1:NS]
    nt = Threads.nthreads()
    for p in 1:npan
        k1 = (p - 1) * nb + 1; k2 = min(k1 + nb - 1, M); w = k2 - k1 + 1
        for q in 1:p-1
            c1 = (q - 1) * nb + 1; c2 = min(c1 + nb - 1, M); K = c2 - c1 + 1
            eL = zeros(Int, w)
            ozaki_slice!(FL, nothing, eL, _transpose_block(L, k1:k2, c1:c2), K, NS, β)
            ozaki_gemms!(G, FL, RY[q], K, w, N, NS)
            eq = eY[q]
            @sync for t in 1:min(nt, N)
                Threads.@spawn begin
                    tmp = _ozaki_tmp(T, β, NS)
                    for j in t:nt:N, i in 1:w
                        _ozaki_sub!(Y, k1 + i - 1, j, G, i, j, eL[i], eq[j], NS, β, tmp)
                    end
                end
            end
        end
        Threads.@threads for j in 1:N
            _diag_block_solve!(Y, L, k1, k2, j)
        end
        RY[p] = zeros(NS * w, N)
        ozaki_slice!(zeros(NS * w, N), RY[p], eY[p], view(Y, k1:k2, 1:N), w, NS, β)
    end
    Y
end

"Forward substitution of the diagonal block: Y[k1:k2, j] ← L[k1:k2, k1:k2]⁻¹ Y[k1:k2, j]."
function _diag_block_solve!(Y::AbstractMatrix{T}, L::AbstractMatrix{T}, k1, k2, j) where {T}
    @inbounds for k in k1:k2
        yk = Y[k, j] / L[k, k]; Y[k, j] = yk
        for i in k+1:k2; Y[i, j] -= L[i, k] * yk; end
    end
end

function _diag_block_solve!(Y::AbstractMatrix{BigFloat}, L::AbstractMatrix{BigFloat}, k1, k2, j)
    @inbounds begin
        nyk = BigFloat(; precision=_prec(Y))
        for k in k1:k2
            ykj = Y[k, j]
            mpfr_div!(ykj, ykj, _el(L, k, k)); mpfr_neg!(nyk, ykj)
            for i in k+1:k2; mpfr_fma!(Y[i, j], _el(L, i, k), nyk, Y[i, j]); end
        end
    end
end
