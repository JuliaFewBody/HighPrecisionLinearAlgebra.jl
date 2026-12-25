# Triangular solves: L X = B (`ltri_solve!`), L Lᵀ x = b (`llt_solve!`), Lᵀ x = b (`lt_solve!`), and the recursive
# L⁻¹ Y with residue products (`trsm_lower_ozaki!`). A factor on disk is read ahead in column order.

"Base leaf of the recursive triangular solves (see `_trsm_leaf`)."
const _TRSM_LEAF = Ref(32)

"""
Leaf of the recursive triangular solves for elements T and m columns of B (`leaf = 0`). Measured on the M6 (8 threads,
n = 500–1000, `benchmark/factor/trsm_leaf_widths.jl`, results/m6_2026-12-12_trsm_*leaf*.tsv): one vector stays at 32 (its
leaves run on one thread); a few columns gain from long leaves (up to 26% at m = 4); BigFloat from m ≈ 400 from short
ones (leaves of 13–24 rows: the products above them are already Ozaki products; 17% at n = m = 1000); else 32. `leaf`
is a bound: the leaves have between leaf/2 and leaf rows, depending on n.
"""
function _trsm_leaf(::Type{T}, m::Int) where {T}
    m <= 1 && return _TRSM_LEAF[]
    if T === BigFloat
        m <= 32 ? 64 : m >= 384 ? 24 : _TRSM_LEAF[]          # 24: leaves of 13–24 rows (16 gave 9–10 at n = 600)
    elseif T <: Union{MultiFloat{Float64,3},MultiFloat{Float64,4}}
        m <= 32 ? 128 : m <= 128 ? 64 : _TRSM_LEAF[]
    elseif T <: MultiFloat{Float64,2}
        m <= 32 ? 64 : _TRSM_LEAF[]
    else
        _TRSM_LEAF[]
    end
end

"Solve L X = B column by column, overwriting B."
function ltri_solve!(B::AbstractMatrix{T}, L::AbstractMatrix{T}) where {T}
    _bf_outer(B) && return _bf_entry(() -> ltri_solve!(B, L), B)
    M, N = size(B)
    size(L) == (M, M) || throw(DimensionMismatch("L is $(size(L)), B has $M rows"))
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
backward sweep computes the block's dot products in parallel. BigFloat b gets new element objects first (`set_bigfloat_entry!`).
A factor on disk is read ahead in column order (stream.jl).
"""
function llt_solve!(b::AbstractVector{T}, L::AbstractMatrix{T}; nb::Int=32) where {T}
    _bf_outer(b) && return _bf_entry(() -> llt_solve!(b, L; nb), b)
    M = length(b)
    size(L) == (M, M) || throw(DimensionMismatch("L is $(size(L)), b has length $M"))
    nb >= 1 || throw(ArgumentError("nb = $nb must be positive"))
    par = Threads.nthreads() > 1 && M >= 2nb
    blocks = [(k1, min(k1 + nb - 1, M)) for k1 in 1:nb:M]
    isempty(blocks) && return b
    _wide_sweeps!(b, L, nb, true) && return b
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
    _bf_outer(b) && return _bf_entry(() -> lt_solve!(b, L; nb), b)
    M = length(b)
    size(L) == (M, M) || throw(DimensionMismatch("L is $(size(L)), b has length $M"))
    nb >= 1 || throw(ArgumentError("nb = $nb must be positive"))
    M == 0 && return b
    _wide_sweeps!(b, L, nb, false) && return b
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

@inline function _dot_sub!(b::AbstractVector{WideFloat{D}}, L::_WideLower{D}, k, r) where {D}
    s = _wide_coldot(L, k, b, r)
    @inbounds b[k] -= s
    nothing
end
@inline function _axpy_rows!(b::AbstractVector{WideFloat{D}}, L::_WideLower{D}, rows, k1, k2) where {D}
    i = first(rows)
    while i + 7 <= last(rows)
        t = _lanes8(b, i)
        for k in k1:k2; t -= _lanes8(L, i, k) * WideFloats.WideVec(@inbounds b[k]); end
        _lanes8!(b, t, i); i += 8
    end
    @inbounds for k in k1:k2, l in i:last(rows); b[l] -= L[l, k] * b[k]; end
end

"""
    trsm_lower_ozaki!(Y, L; leaf=0) -> Y

Y ← L⁻¹Y (L lower triangular, its upper triangle is not read). Recursive: with L = [L₁₁ 0; L₂₁ L₂₂] and Y = [Y₁; Y₂],
Y₁ ← L₁₁⁻¹Y₁, Y₂ −= L₂₁Y₁ (a residue product, `gemm_ozaki!`), Y₂ ← L₂₂⁻¹Y₂. Blocks of at most `leaf` rows are solved
in extended precision, the columns of Y in parallel, for WideFloat eight at a time. `leaf` ≤ 0: 128 rows for WideFloat, else chosen by
the element type and the number of columns of Y (`_trsm_leaf`, as for `trsm_lower_unit!`).
Element types other than BigFloat, MultiFloat and WideFloat use `ltri_solve!`.
"""
function trsm_lower_ozaki!(Y::AbstractMatrix{T}, L::AbstractMatrix{T}; leaf::Int=0) where {T}
    _bf_outer(Y) && return _bf_entry(() -> trsm_lower_ozaki!(Y, L; leaf), Y)
    M = size(Y, 1)
    size(L) == (M, M) || throw(DimensionMismatch("L is $(size(L)), Y has $M rows"))
    T === BigFloat || T <: Union{MultiFloat,WideFloat} || return ltri_solve!(Y, L)
    leaf <= 0 && (leaf = T <: WideFloat ? _WIDE_LEAF[] : _trsm_leaf(T, size(Y, 2)))
    M == 0 || _trsm_rec!(Y, L, 1, M, leaf)
    Y
end

function _trsm_rec!(Y, L, k1, k2, leaf)
    k2 - k1 + 1 <= leaf && return _trsm_block!(Y, L, k1, k2)
    eltype(Y) <: WideFloat && _wide_ifma_trsm(Y, L, k2 - k1 + 1) && _ifma_call(_trsm_wide_ifma!, Y, L, k1, k2)::Bool && return
    m = eltype(Y) <: WideFloat ? k1 - 1 + leaf * cld(cld(k2 - k1 + 1, leaf), 2) : (k1 + k2) ÷ 2      # (whole blocks)
    _trsm_rec!(Y, L, k1, m, leaf)
    _gemm!(view(Y, m+1:k2, :), view(L, m+1:k2, k1:m), view(Y, k1:m, :); sub=true)
    _trsm_rec!(Y, L, m + 1, k2, leaf)
end

"Y[k1:k2, :] ← L[k1:k2, k1:k2]⁻¹ Y[k1:k2, :]."
_trsm_block!(Y::AbstractMatrix{WideFloat{D}}, L, k1, k2) where {D} = _trsm_leaf_wide!(Y, L, k1, k2, Val(D))
function _trsm_block!(Y, L, k1, k2)
    N = size(Y, 2)
    if Threads.nthreads() == 1 || N == 1
        for j in 1:N; _diag_block_solve!(Y, L, k1, k2, j); end
    else
        Threads.@threads for j in 1:N; _diag_block_solve!(Y, L, k1, k2, j); end
    end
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
