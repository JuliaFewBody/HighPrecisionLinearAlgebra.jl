# LU with partial pivoting and triangular solves. Columns are split recursively in half (Toledo), and the
# trailing updates are matrix products (Ozaki scheme). Only leaves of width `leaf` stay in extended precision
# (parallel over row blocks).

"|x| > |y| (no allocation for BigFloat)."
@inline _absgt(x, y) = abs(x) > abs(y)

@inline _absgt(x::BigFloat, y::BigFloat) = ccall((:mpfr_cmpabs, :libmpfr), Int32, (Ref{BigFloat}, Ref{BigFloat}), x, y) > 0

@inline _iszero_mp(x) = iszero(x)

@inline _iszero_mp(x::BigFloat) = _sgn(x) == 0 && !isnan(x)

# Divide column j below the diagonal by the pivot (rows `rows`)
function _lu_scale!(A::AbstractMatrix, rows, j)
    @inbounds d = inv(A[j, j])
    @inbounds for i in rows; A[i, j] *= d; end
end

function _lu_scale!(A::AbstractMatrix{BigFloat}, rows, j)
    @inbounds d = A[j, j]
    @inbounds for i in rows; x = A[i, j]; mpfr_div!(x, x, d); end
end

# A[rows, c] −= A[rows, j] A[j, c] for c ∈ cols
function _lu_rank1!(A::AbstractMatrix, rows, j, cols)
    @inbounds for c in cols
        a = A[j, c]
        for i in rows; A[i, c] -= A[i, j] * a; end
    end
end

function _lu_rank1!(A::AbstractMatrix{BigFloat}, rows, j, cols)
    na = BigFloat(; precision=_prec(A))
    @inbounds for c in cols
        mpfr_neg!(na, A[j, c])
        for i in rows; x = A[i, c]; mpfr_fma!(x, A[i, j], na, x); end
    end
end

"Position of the largest |A[prow[k], col]|, k ∈ ks (the first of equal ones), and that element."
function _lu_argmax(A, prow, ks, col)
    best = first(ks); bv = @inbounds A[prow[best], col]
    @inbounds for k in ks
        y = A[prow[k], col]
        _absgt(y, bv) && (best = k; bv = y)
    end
    best, bv
end

"""
Rows at positions ks of step j: L[i,j] = A[i,j]/U[j,j], A[i,c] −= L[i,j] U[j,c] for c ∈ j+1:s2 (r = prow[j] the
pivot row), and the position of the largest |A[·, j+1]| among them (0 if j = s2). The operations of `_lu_scale!` and
`_lu_rank1!`.
"""
function _lu_elim_rows!(A::AbstractMatrix, prow, j, s2, r, ks, d, nu)
    best = 0; bv = zero(eltype(A))
    @inbounds for k in ks
        i = prow[k]
        x = A[i, j] * d; A[i, j] = x
        for c in j+1:s2; A[i, c] -= x * A[r, c]; end
        if j < s2
            y = A[i, j+1]
            (best == 0 || _absgt(y, bv)) && (best = k; bv = y)
        end
    end
    best, bv
end

function _lu_elim_rows!(A::AbstractMatrix{BigFloat}, prow, j, s2, r, ks, d, nu)
    best = 0; bv = d
    @inbounds for k in ks
        i = prow[k]
        x = A[i, j]; mpfr_div!(x, x, d)
        for c in j+1:s2; y = A[i, c]; mpfr_fma!(y, x, nu[c - j], y); end
        if j < s2
            y = A[i, j+1]
            (best == 0 || _absgt(y, bv)) && (best = k; bv = y)
        end
    end
    best, bv
end

# element operations per task of a step of `_lu_subpanel!`
_lu_work_unit(::AbstractMatrix{BigFloat}) = 128
_lu_work_unit(::AbstractMatrix{MultiFloat{Float64,N}}) where {N} = 2048 ÷ N^2
_lu_work_unit(::AbstractMatrix) = 2048

"""
Factor columns s1:s2 at positions s1:m (rows prow[s1:m], already updated by all earlier columns) with partial pivoting,
right-looking inside the sub-panel; rows do not move (only prow and pos). Return the first zero pivot (0 if none).
With enough rows a team of tasks splits the positions s1:m and meets once per column (`_lu_bwait`): the last to arrive
reduces the partial pivot searches and does the swap.
"""
function _lu_subpanel!(A::AbstractMatrix{T}, prow, pos, s1, s2, m, ipiv) where {T}
    nt = clamp((m - s1 + 1) * (s2 - s1 + 1) ÷ _lu_work_unit(A), 1, Threads.nthreads())
    rng = collect(Iterators.partition(s1:m, cld(m - s1 + 1, nt))); nt = length(rng)   # positions of each task
    nu = T === BigFloat ? [BigFloat(; precision=_prec(A)) for _ in 1:s2-s1] : T[]
    res = Vector{Tuple{Int,T}}(undef, nt)                     # partial pivot searches (position, element)
    st = Ref((0, zero(T), 0))                                 # (pivot position p, d, info) of the current step
    function step!(j)                                         # the last task: choose the pivot of column j, swap
        p, bv = res[1]
        for t in 2:length(res); res[t][1] != 0 && (p == 0 || _absgt(res[t][2], bv)) && ((p, bv) = res[t]); end
        ipiv[j] = p
        if p != j
            prow[j], prow[p] = prow[p], prow[j]; pos[prow[j]] = j; pos[prow[p]] = p
        end
        r = prow[j]; info = st[][3]
        if _iszero_mp(@inbounds A[r, j])
            st[] = (0, zero(T), info == 0 ? j : info)         # p = 0: no elimination
        else
            T === BigFloat && @inbounds for c in j+1:s2; mpfr_neg!(nu[c - j], A[r, c]); end
            st[] = (p, T === BigFloat ? (@inbounds A[r, j]) : inv(@inbounds A[r, j]), info)
        end
    end
    function work(t, bar)
        ks = rng[t]
        res[t] = isempty(ks) ? (0, zero(T)) : _lu_argmax(A, prow, ks, s1)
        for j in s1:s2
            bar === nothing ? step!(j) : _lu_bwait(() -> step!(j), bar)
            p, d, _ = st[]
            kr = max(first(ks), j + 1):last(ks)
            if isempty(kr)
                res[t] = (0, zero(T))
            elseif p == 0                                     # zero pivot: only the search for the next column
                res[t] = j < s2 ? _lu_argmax(A, prow, kr, j + 1) : (0, zero(T))
            else
                res[t] = _lu_elim_rows!(A, prow, j, s2, prow[j], kr, d, nu)
            end
        end
    end
    if nt == 1
        work(1, nothing)
    else
        bar = _Barrier(nt)
        @sync for t in 1:nt; Threads.@spawn work(t, bar); end
    end
    st[][3]
end

"As `_bwait`, and the last task to arrive runs f() before the others go on."
@inline function _lu_bwait(f, b::_Barrier, spinlimit::Int=4096)
    g = b.gen[]
    if Threads.atomic_add!(b.cnt, 1) == b.n - 1
        f()
        b.cnt[] = 0
        Threads.atomic_add!(b.gen, 1)
    else
        spins = 0
        while b.gen[] == g
            spins += 1
            spins >= spinlimit ? (yield(); spins = 0) : ccall(:jl_cpu_pause, Cvoid, ())
        end
    end
    nothing
end

"""
Factor columns c1:c2 over rows c1:m (right-looking, partial pivoting); swaps touch only columns c1:c2. Return the first
zero pivot (0 if none). With c2 ≤ m this is `_lu_subpanel!` (a team of tasks that meets once per column at a spinning
barrier; rows stay in place during the panel and the swaps are applied to columns c1:c2 at the end), else
`_lu_leaf_fj!`. The operations are the same, so the factors are bit-identical. Measured 2026-12-12 11:28 (M6,
8 threads, 2000 × 16 panels): the old fork-join per column took 26 µs per column for Float64x2.
"""
function _lu_leaf!(A::AbstractMatrix, c1::Int, c2::Int, ipiv::Vector{Int})
    m = size(A, 1)
    c2 <= m || return _lu_leaf_fj!(A, c1, c2, ipiv)
    prow = collect(1:m); pos = collect(1:m)
    info = _lu_subpanel!(A, prow, pos, c1, c2, m, ipiv)
    _swaprows!(A, ipiv, c1:c2, c1:c2)
    info
end

"As `_lu_leaf!`, with one fork-join per column (rows swapped as they are chosen); also for c2 > m."
function _lu_leaf_fj!(A::AbstractMatrix, c1::Int, c2::Int, ipiv::Vector{Int})
    m = size(A, 1); info = 0
    @inbounds for j in c1:c2
        j > m && break
        p = j
        for i in j+1:m; _absgt(A[i, j], A[p, j]) && (p = i); end
        ipiv[j] = p
        if p != j
            for c in c1:c2; A[j, c], A[p, c] = A[p, c], A[j, c]; end
        end
        if _iszero_mp(A[j, j])
            info == 0 && (info = j)
            continue
        end
        rows = j+1:m
        isempty(rows) && continue
        f = r -> (_lu_scale!(A, r, j); j < c2 && _lu_rank1!(A, r, j, j+1:c2))
        # one fork-join per column for the division and the update
        Threads.nthreads() == 1 || length(rows) * (c2 - j + 1) < 512 ? f(rows) : _foreach_chunk(f, rows)
    end
    info
end

"""
Apply the row swaps ipiv[r] (in order, or reversed) to columns cols. Columns outer (the order of LAPACK's dlaswp): each
column of the column-major A is visited once, its swaps in the order of r (the same transpositions per column as rows
outer, so the same result).
"""
function _swaprows!(A::AbstractMatrix, ipiv::Vector{Int}, r, cols; rev::Bool=false)
    isempty(cols) && return nothing
    rr = rev ? reverse(r) : r
    f = cs -> begin
        @inbounds for c in cs
            for j in rr
                p = ipiv[j]
                p == j && continue
                A[j, c], A[p, c] = A[p, c], A[j, c]
            end
        end
    end
    Threads.nthreads() == 1 || length(cols) < 64 ? f(cols) : _foreach_chunk(f, cols)
    nothing
end

"""
Balancing of the inner dimension of the LU's products C −= A B (bit 1: the Schur update of `_lu_rec!`, bit 2: the
products in its solves of A12, `drops=true`; 0: off). For A whose rows lie far apart (one row ×2^60, rows 2^(±i/8)),
row k of B (a row of U) has the size r_k of its row and column k of A (a column of L) r_i / r_k: the Ozaki product
takes one scale per column of B and per row of A, so the small rows of B and the small entries of A lose the spread
of the r_k (Float64x2, M = 500, 2026-12-13: row-wise backward error max_j |PA − LU|_ij / max_j |PA|_ij 5.1e-18 with one
row ×2^60, 9.3e-27 with rows 2^(−i/8); balanced 1.3e-30 and 6.2e-30, the scalar LU 1.4e-30 and 6.5e-30; one row ×2^60
needs both bits, graded rows mainly bit 1). When the row maxima of B spread over
more than 2^`_LU_LEFT_SPREAD`, the product is A D · D⁻¹ B with D = diag(2^e_k), e_k the exponent of the largest
|B[k, :]|: exact powers of 2, so only the rounding of the product changes. Below that spread the bits are those
without it.
"""
const _LU_BALANCE = Ref(3)
const _LU_BALANCED = Threads.Atomic{Int}(0)              # balanced products (tests)

"C −= A B, with the inner dimension balanced (`_LU_BALANCE`, bit `bit`) when the row maxima of B spread far."
function _lu_gemm!(C::AbstractMatrix{T}, A::AbstractMatrix{T}, B::AbstractMatrix{T}, bit::Int) where {T}
    K, N = size(B)
    (_LU_BALANCE[] & bit != 0 && K > 1 && N > 0 && size(A, 1) > 0 && T <: Union{BigFloat,MultiFloat{Float64}}) ||
        return _gemm!(C, A, B; sub=true)
    e = Vector{Int}(undef, K)
    _row_scales!(e, (i, j) -> _el(B, i, j), 1:K, N, 0)
    lo = typemax(Int); hi = typemin(Int)
    for x in e; x == typemin(Int) && continue; lo = min(lo, x); hi = max(hi, x); end
    # MultiFloat: limbs scaled one by one stay exact away from the ends of the Float64 exponents
    (hi == typemin(Int) || hi - lo <= _LU_LEFT_SPREAD || (T <: MultiFloat && (lo < -800 || hi > 800))) &&
        return _gemm!(C, A, B; sub=true)
    Threads.atomic_add!(_LU_BALANCED, 1)
    for k in 1:K; e[k] == typemin(Int) && (e[k] = 0); end
    _lu_gemm_bal!(C, A, B, e)
end

# MultiFloat: scaled copies (bits types)
function _lu_gemm_bal!(C::AbstractMatrix{T}, A::AbstractMatrix{T}, B::AbstractMatrix{T}, e) where {T<:MultiFloat}
    sc(x, d) = T(map(l -> ldexp(l, d), x._limbs))
    As = similar(A, size(A)); Bs = similar(B, size(B))
    fa(cs) = @inbounds for k in cs, i in axes(A, 1)
        As[i, k] = sc(A[i, k], e[k])
    end
    fb(js) = @inbounds for j in js, k in axes(B, 1)
        Bs[k, j] = sc(B[k, j], -e[k])
    end
    _par_rows(fa, 1:size(A, 2), size(A, 1)); _par_rows(fb, 1:size(B, 2), size(B, 1))
    _gemm!(C, As, Bs; sub=true)
end

# BigFloat: in place (exact for any exponent), undone after the product
function _lu_gemm_bal!(C::AbstractMatrix{BigFloat}, A::AbstractMatrix{BigFloat}, B::AbstractMatrix{BigFloat}, e)
    fa(cs, s) = @inbounds for k in cs, i in axes(A, 1)
        x = A[i, k]; mpfr_mul_2si!(x, x, s * e[k])
    end
    fb(js, s) = @inbounds for j in js, k in axes(B, 1)
        x = B[k, j]; mpfr_mul_2si!(x, x, -s * e[k])
    end
    sca!(s) = _par_rows(cs -> fa(cs, s), 1:size(A, 2), size(A, 1))
    scb!(s) = _par_rows(js -> fb(js, s), 1:size(B, 2), size(B, 1))
    sca!(1); scb!(1)
    try
        _gemm!(C, A, B; sub=true)
    finally
        sca!(-1); scb!(-1)
    end
end

function _lu_rec!(A::AbstractMatrix, c1::Int, c2::Int, ipiv::Vector{Int}, leaf::Int)
    m = size(A, 1); n = c2 - c1 + 1
    n <= leaf && return _lu_leaf!(A, c1, c2, ipiv)
    h = c1 + n ÷ 2 - 1
    info = _lu_rec!(A, c1, h, ipiv, leaf)
    _swaprows!(A, ipiv, c1:h, h+1:c2)
    A12 = view(A, c1:h, h+1:c2)
    trsm_lower_unit!(A12, view(A, c1:h, c1:h); drops=true)     # rows of A12 may lie far apart (`_TRSM_RES_DROP`)
    h < m && _lu_gemm!(view(A, h+1:m, h+1:c2), view(A, h+1:m, c1:h), A12, 1)
    info2 = h < m ? _lu_rec!(A, h+1, c2, ipiv, leaf) : 0
    _swaprows!(A, ipiv, h+1:min(c2, m), c1:h)
    info != 0 ? info : info2
end

# Left-looking path with SME residue products: methods in lu_left_sme.jl (`_lu_left_sme!(A, ipiv; nb, times)` returns
# info).
function _lu_left_sme! end

# Left-looking path with dgemm products and the digits of WideFloats.jl: methods in lu_left_wide.jl.
const _WIDE_LU = Ref(true)
const _WIDE_LU_NB = Ref(64)          # panel width, a multiple of `_WIDE_LU_SW`
function _lu_left_wide! end
function _wide_lu end

# Residue-form triangular solves for many right-hand sides: methods in trsm_res.jl (`_trsm_res_use(B, n)` says whether
# `trsm_lower_unit!` / `trsm_upper!` take it, `_trsm_res!(B, T, upper, leaf)` solves).
function _trsm_res_use end
function _trsm_res! end
function _trsm_res_drops end

"Whether `lu_ozaki!` can take `method=:left`: BigFloat or Float64xN elements and SME residue products (`has_sme`)."
_lu_left_ok(A) = eltype(A) <: Union{BigFloat,MultiFloat{Float64}} && has_sme()

"""
`method=:auto` takes `:left` from min(m, n) = `_LU_LEFT_MIN` when the largest entries of the nonzero rows of A lie within
2^`_LU_LEFT_SPREAD` of each other. Speed (square, 8 threads, Apple M6, 2026-12-11): the two paths are about equally fast
at 200 (Float64x2, Float64x4, BigFloat 512 bits) or 128 (Float64x3, BigFloat 212 bits); at 300 `:left` is 1.26–1.54×
faster, at 1000 1.47–1.80×. Accuracy (n = 300, solves against a reference in higher precision, rows of a random matrix
scaled by powers of 2 spread over 2^S): at S = 12 `:left` is within 0.27–0.94× of the error of `:recursive` (Float64x2,
Float64x4, BigFloat 212 and 512 bits); at S = 16 up to 2.4× (Float64x2) and 4–13× (the others) worse, at S = 24
13–3800× (Float64x2): the rows of L have one fixed scale (src/factor/lu_left_sme.jl). Checking the rows costs about 1 ms
at n = 2000.
"""
const _LU_LEFT_MIN = 256
const _LU_LEFT_SPREAD = 12

"Whether the exponents of the row maxima of A (nonzero rows) lie within `_LU_LEFT_SPREAD` bits of each other."
function _lu_rows_close(A::AbstractMatrix)
    m, n = size(A)
    e = Vector{Int}(undef, m)
    _row_scales!(e, (i, j) -> _el(A, i, j), 1:m, n, 0)
    lo = typemax(Int); hi = typemin(Int)
    for x in e; x == typemin(Int) && continue; lo = min(lo, x); hi = max(hi, x); end
    hi == typemin(Int) || hi - lo <= _LU_LEFT_SPREAD
end

"""
    lu_ozaki!(A; leaf=16, method=:auto, nb=0, times=nothing) -> (ipiv, info)

Overwrite A with its LU factorization P A = L U with partial pivoting (unit lower L below the diagonal, U on and
above it; the layout of LAPACK getrf). Row j was swapped with row ipiv[j]. info is the first zero pivot (0 if none).

`method`:
- `:recursive`: columns split recursively in half (Toledo); the trailing updates are Ozaki products, leaves of width
  `leaf` stay in extended precision.
- `:left`: left-looking (Crout order) with the residues of L and U kept between the products, which run on the SME
  unit (src/factor/lu_left_sme.jl); needs BigFloat or Float64xN elements and `has_sme()` (else, and for A with NaN,
  ±Inf or BigFloat exponents beyond ±2^40, `:recursive` is used, as `qr_ozaki!` uses `:blocked`). `nb` is its panel width
  (0: the default, 64) and `times` (a `Dict{Symbol,Float64}`) receives its phases. The same pivots as `:recursive`
  (unless two candidates agree to rounding) and factors equal to rounding. Its errors are normwise per column of U
  (about u·max|U[:, c]|, the rows of L have the fixed scale 1), so it is not invariant under scaling the rows of A:
  solves with rows of very different size lose up to the spread of the row sizes (Float64x2, n = 300, half of the rows
  scaled by 2^−40: solve error 7.5·10¹⁰ u against 75 u with `:recursive`; random matrices: 27 u against 58 u). Faster
  from about n = 200 (n = 1000: 1.5–1.8×).
- `:auto` (default): `:left` when it can be taken, min(m, n) ≥ 256 and the row maxima of A lie within 2^12 of each
  other (there `:left` is as accurate as `:recursive`), else `:recursive`.
"""
function lu_ozaki!(A::AbstractMatrix{T}; leaf::Int=16, method::Symbol=:auto, nb::Int=0, times=nothing) where {T}
    _bf_outer(A) && return _bf_entry(() -> lu_ozaki!(A; leaf, method, nb, times), A)
    method in (:auto, :left, :recursive) || throw(ArgumentError("unknown method $method (:auto, :left, :recursive)"))
    leaf >= 1 || throw(ArgumentError("leaf = $leaf must be positive"))
    nb >= 0 || throw(ArgumentError("nb must be positive (0: the default)"))
    m, n = size(A); k = min(m, n)
    ipiv = collect(1:k)
    # `:left` makes its own residues: NaN, ±Inf and BigFloat exponents beyond ±2^40 would count as 0 there (2026-12-12
    # review), so such A goes to `:recursive`, whose products propagate them as the generic method does.
    # Without SME or for other element types `:left` is `:recursive`, as `qr_ozaki!` takes `:blocked` (2026-12-12 review 7).
    if ((method === :left && _lu_left_ok(A)) || (method === :auto && k >= _LU_LEFT_MIN && _lu_left_ok(A) && _lu_rows_close(A))) &&
       _allfinite(A)
        k == 0 && return ipiv, 0
        return ipiv, (nb > 0 ? _lu_left_sme!(A, ipiv; nb, times) : _lu_left_sme!(A, ipiv; times))
    end
    k == 0 && return ipiv, 0
    info = method !== :recursive && _wide_lu(A, k) && _lu_rows_close(A) && _allfinite(A) &&
           _lu_left_wide!(n > k ? view(A, :, 1:k) : A, ipiv; nb=nb > 0 ? nb : _WIDE_LU_NB[], times) ? 0 : _lu_rec!(A, 1, k, ipiv, leaf)
    if n > k                                        # wide: swaps and L⁻¹ on the remaining columns
        _swaprows!(A, ipiv, 1:k, k+1:n)
        trsm_lower_unit!(view(A, 1:k, k+1:n), view(A, 1:k, 1:k); drops=true)
    end
    ipiv, info
end

"""
    lu_solve!(B, LU, ipiv) -> B

Solve A X = B with the factorization from `lu_ozaki!` of a square A, overwriting B (BigFloat: new element objects
first, `set_bigfloat_entry!`). B has n rows (else DimensionMismatch). A singular factorization (info > 0) is not checked:
the zero pivot gives Inf and NaN (`LinearAlgebra.lu` and `\` throw SingularException).
"""
function lu_solve!(B::AbstractVecOrMat{T}, LU::AbstractMatrix{T}, ipiv::Vector{Int}) where {T}
    _bf_outer(B) && return _bf_entry(() -> lu_solve!(B, LU, ipiv), B)
    n = LinearAlgebra.checksquare(LU)              # 2026-12-12 review: no checks with @inbounds wrote outside B
    size(B, 1) == n == length(ipiv) ||
        throw(DimensionMismatch("B has $(size(B, 1)) rows, the factorization $n × $n with $(length(ipiv)) pivots"))
    all(p -> 1 <= p <= n, ipiv) || throw(ArgumentError("ipiv has entries outside 1:$n"))
    Bm = B isa AbstractVector ? reshape(B, :, 1) : B
    _swaprows!(Bm, ipiv, 1:length(ipiv), 1:size(Bm, 2))
    _lu_solve_lower!(Bm, LU)                       # scales the rows when U's rows spread (`_LU_SOLVE_ROWS`)
    trsm_upper!(Bm, LU)                            # scales U's columns when they spread (`_LU_SOLVE_SCALE`)
    B
end

"""
Row scaling of the lower solve in `lu_solve!` (09:28): when the row maxima of U span more than
`_LU_SOLVE_SCALE_SPREAD` bits (A with rows of very different sizes), solve (D⁻¹ L D) Z = D⁻¹ B, Y = D Z with D = 2^e_i
(e_i: exponent of the largest entry of row i of U; 09:58: the row sizes estimated from L and U, `_LU_SOLVE_ROWS_L`). Only
when the solve can use an Ozaki product or the residue form (`_trsm_lower_ozaki`, gate `_LU_SOLVE_SCALE_GATE`, 09:58).
The scaling is exact. With B = P·I (`inv_ozaki`), column k of Y below its 1 is r_i/r_k smaller (r_i: size of row i
of A), and the products rounded those rows at the scale of the 1.
false: L as given.
"""
const _LU_SOLVE_ROWS = Ref(true)
"""
Row sizes for `_LU_SOLVE_ROWS` (09:58): true: f_i = max over k ≤ i of (exponent of L_ik) + e_k, an estimate of the size of
row i of P·A; false: e_i, the row maxima of U (09:28). U's rows also carry the column sizes of A (e_i ≈ r_i + max_{j≥i} c_j),
so with e the entries of D⁻¹ L D grew to ~2^80 on A with graded rows and columns and the residue-form products lost
bits (x4 n = 1000: 1.5e-61 → 4.52e-57). f keeps D⁻¹ L D near L of the unscaled A.
"""
const _LU_SOLVE_ROWS_L = Ref(true)

"Exponents of the row sizes (`_LU_SOLVE_ROWS_L`) from the factors LU, or nothing when D = I is kept (as `_lu_col_expos`)."
function _lu_row_expos(LU::AbstractMatrix)
    n = size(LU, 1); e = fill(typemin(Int), n)
    @inbounds for j in 1:n, i in 1:j
        x = _lu_expo(LU[i, j]); x === nothing || (e[i] = max(e[i], x))
    end
    lo, hi = extrema(e)
    lo == typemin(Int) && return nothing
    hi - lo <= _LU_SOLVE_SCALE_SPREAD[] && return nothing
    if _LU_SOLVE_ROWS_L[]                          # f_i = max_{k ≤ i} (expo(L_ik) + e_k); L_ii = 1. |L_ik| ≤ 1 puts f_i in
        f = copy(e)                                # [e_i, max e], so L is read only when e spreads
        @inbounds for k in 1:n, i in k+1:n
            x = _lu_expo(LU[i, k]); x === nothing || (f[i] = max(f[i], x + e[k]))
        end
        e = f; lo, hi = extrema(e)
        hi - lo <= _LU_SOLVE_SCALE_SPREAD[] && return nothing
    end
    eltype(LU) <: MultiFloat && max(-lo, hi) > 600 && return nothing     # keep the low limbs clear of underflow
    e
end

function _lu_solve_lower!(B::AbstractMatrix{T}, LU::AbstractMatrix{T}) where {T}
    n = size(LU, 1); M = size(B, 2); leaf = _trsm_leaf(T, M)
    e = _LU_SOLVE_ROWS[] && M > 1 && n > 1 && (T === BigFloat || T <: MultiFloat{Float64}) &&
        (!_LU_SOLVE_SCALE_GATE[] || _trsm_lower_ozaki(B, LU, leaf)) ? _lu_row_expos(LU) : nothing
    e === nothing && return trsm_lower_unit!(B, LU; leaf)
    prec = T === BigFloat ? _prec(LU) : 0
    Ls = Matrix{T}(undef, n, n)                    # D⁻¹ L D; the diagonal and upper triangle (not read) share LU's entries
    cols = js -> (@inbounds for j in js
                      for i in 1:j; Ls[i, j] = LU[i, j]; end
                      for i in j+1:n; Ls[i, j] = _lu_scaled(LU[i, j], e[j] - e[i], prec); end
                  end)
    Threads.nthreads() == 1 || n * n < _MIN_WORK ? cols(1:n) : _foreach_chunk(cols, 1:n)
    rows = s -> (js -> (@inbounds for j in js, i in 1:n; B[i, j] = _lu_scale!(B[i, j], s * e[i]); end))
    Threads.nthreads() == 1 || n * M < _MIN_WORK ? rows(-1)(1:M) : _foreach_chunk(rows(-1), 1:M)
    trsm_lower_unit!(B, Ls; leaf)                  # Z = D⁻¹ Y
    Threads.nthreads() == 1 || n * M < _MIN_WORK ? rows(1)(1:M) : _foreach_chunk(rows(1), 1:M)
    B
end

"""
Column scaling of the upper solve `trsm_upper!` (07:58 in `lu_solve!`, 08:58 for every caller): when the column maxima of U span more than
`_LU_SOLVE_SCALE_SPREAD` bits (A with columns of very different sizes), solve (U D⁻¹) Y = B, X = D⁻¹ Y with D = 2^e_j
(e_j: exponent of the largest entry of column j of U). The scaling is exact. Scalar arithmetic is scale-equivariant, so
only the residue products (`_gemm!`, per-row/per-column scales) change: with D, U's rows and X's columns no longer span
the column sizes of A. false: U as given.
"""
const _LU_SOLVE_SCALE = Ref(true)
const _LU_SOLVE_SCALE_SPREAD = Ref(16)
"Scan U only when the scaling can change the result (`_trsm_upper_ozaki`, 09:28). false: scan for every B of 2+ columns (tests, timings)."
const _LU_SOLVE_SCALE_GATE = Ref(true)

_lu_expo(x::BigFloat) = iszero(x) || !isfinite(x) ? nothing : exponent(x)
_lu_expo(x::MultiFloat) = (x0 = x._limbs[1]; iszero(x0) || !isfinite(x0) ? nothing : exponent(x0))
_lu_expo(x) = nothing
_lu_scaled(x::BigFloat, e, prec) = (z = BigFloat(; precision=prec); mpfr_mul_2si!(z, x, e); z)
_lu_scaled(x::MultiFloat{Float64,N}, e, prec) where {N} = MultiFloat{Float64,N}(ntuple(l -> ldexp(x._limbs[l], e), Val(N)))
_lu_scale!(x::BigFloat, e) = (mpfr_mul_2si!(x, x, e); x)
_lu_scale!(x::MultiFloat, e) = _lu_scaled(x, e, 0)

"Exponents e_j of the column maxima of U (upper triangle), or nothing when D = I is kept (small spread, zero or non-finite column, far exponents)."
function _lu_col_expos(U::AbstractMatrix)
    n = size(U, 1); e = Vector{Int}(undef, n)
    @inbounds for j in 1:n
        m = typemin(Int)
        for i in 1:j
            x = _lu_expo(U[i, j]); x === nothing || (m = max(m, x))
        end
        m == typemin(Int) && return nothing
        e[j] = m
    end
    lo, hi = extrema(e)
    hi - lo <= _LU_SOLVE_SCALE_SPREAD[] && return nothing
    eltype(U) <: MultiFloat && max(-lo, hi) > 600 && return nothing     # keep the low limbs clear of underflow
    e
end

function _trsm_upper_scaled!(B::AbstractMatrix{T}, U::AbstractMatrix{T}, leaf::Int) where {T}
    n = size(U, 1); M = size(B, 2)
    e = _LU_SOLVE_SCALE[] && M > 1 && n > 1 && (T === BigFloat || T <: MultiFloat{Float64}) &&
        (!_LU_SOLVE_SCALE_GATE[] || _trsm_upper_ozaki(B, U, leaf)) ? _lu_col_expos(U) : nothing
    e === nothing && return _trsm_upper!(B, U, leaf)
    prec = T === BigFloat ? _prec(U) : 0
    Us = Matrix{T}(undef, n, n)                    # U D⁻¹; the lower triangle (not read) shares U's entries
    cols = js -> (@inbounds for j in js
                      for i in 1:j; Us[i, j] = _lu_scaled(U[i, j], -e[j], prec); end
                      for i in j+1:n; Us[i, j] = U[i, j]; end
                  end)
    Threads.nthreads() == 1 || n * n < _MIN_WORK ? cols(1:n) : _foreach_chunk(cols, 1:n)
    _trsm_upper!(B, Us, leaf)                      # Y = D X
    rows = js -> (@inbounds for j in js, i in 1:n; B[i, j] = _lu_scale!(B[i, j], -e[i]); end)
    Threads.nthreads() == 1 || n * M < _MIN_WORK ? rows(1:M) : _foreach_chunk(rows, 1:M)
    B
end

"""
Whether `_trsm_upper!(B, U, leaf)` (`trsm_lower_unit!(B, L; leaf)` for `_trsm_lower_ozaki`, 09:58) can use the residue
form or an Ozaki product (`_gemm_ozaki`). Only these change under the column (row) scaling: scalar arithmetic and
`gemm_mt!` are exact under powers of 2 (barring under/overflow), so otherwise
D would only cost the scan of U. The blocks of level d have ⌊n/2^d⌋ or ⌈n/2^d⌉ rows; both sizes are tested at every
level (log2(n/leaf) steps), so the answer does not rest on `matmul_time` falling with the size (the number of moduli
steps with K; the top product alone gave the same answer for n ≤ 4000 at 1 and 4 threads, 09:28).
"""
_trsm_upper_ozaki(B::AbstractMatrix, U::AbstractMatrix, leaf::Int) = _trsm_ozaki(B, U, leaf, true)
_trsm_lower_ozaki(B::AbstractMatrix, L::AbstractMatrix, leaf::Int) = _trsm_ozaki(B, L, leaf, false)

function _trsm_ozaki(B::AbstractMatrix, Tm::AbstractMatrix, leaf::Int, upper::Bool)
    lo = hi = size(Tm, 1); M = size(B, 2)
    while true
        for s in (lo, hi)                          # upper: B1 -= U12 B2 (s ÷ 2 rows); lower: B2 -= L21 B1 (s - s ÷ 2 rows)
            (_trsm_res_use(B, s) || s > leaf && (upper ? _gemm_ozaki(Tm, s ÷ 2, M, s - s ÷ 2) :
                                                         _gemm_ozaki(Tm, s - s ÷ 2, M, s ÷ 2))) && return true
        end
        hi > leaf || return false
        lo, hi = lo ÷ 2, cld(hi, 2)
    end
end

"Square triangle with as many rows as B and a positive leaf (2026-12-12 review: the leaves write with @inbounds)."
function _trsm_check(B, L, leaf)
    n = LinearAlgebra.checksquare(L)
    size(B, 1) == n || throw(DimensionMismatch("B has $(size(B, 1)) rows, the triangle is $n × $n"))
    leaf >= 1 || throw(ArgumentError("leaf = $leaf must be positive"))
    n
end

"""
    trsm_lower_unit!(B, L; leaf=0) -> B

B ← L⁻¹ B for unit lower triangular L (the diagonal and upper triangle are not read). L is split recursively and the
off-diagonal blocks are matrix products; blocks of at most `leaf` rows are solved directly (0: chosen by the element
type and the number of columns of B, `_trsm_leaf`). `drops=true` (the LU's own solves): B whose rows lie far apart is
split as here, not solved in residue form (`_trsm_res_drops`).
"""
function trsm_lower_unit!(B::AbstractMatrix{T}, L::AbstractMatrix{T}; leaf::Int=0, drops::Bool=false) where {T}
    _bf_outer(B) && return _bf_entry(() -> trsm_lower_unit!(B, L; leaf, drops), B)
    leaf == 0 && (leaf = _trsm_leaf(T, size(B, 2)))
    n = _trsm_check(B, L, leaf)
    n == 0 && return B
    _trsm_res_use(B, n) && !(drops && _trsm_res_drops(B, false)) && return _trsm_res!(B, L, false, leaf)     # many columns: residue form (trsm_res.jl)
    if n <= leaf
        f = cols -> _fwd_unit!(B, L, cols)
        Threads.nthreads() == 1 || n * n * size(B, 2) < _MIN_WORK ? f(axes(B, 2)) : _foreach_chunk(f, axes(B, 2))
        return B
    end
    h = n ÷ 2
    B1 = view(B, 1:h, :); B2 = view(B, h+1:n, :)
    trsm_lower_unit!(B1, view(L, 1:h, 1:h); leaf, drops)
    drops ? _lu_gemm!(B2, view(L, h+1:n, 1:h), B1, 2) : _gemm!(B2, view(L, h+1:n, 1:h), B1; sub=true)
    trsm_lower_unit!(B2, view(L, h+1:n, h+1:n); leaf, drops)
    B
end

function _fwd_unit!(B::AbstractMatrix, L, cols)
    n = size(L, 1)
    @inbounds for j in cols, k in 1:n
        b = B[k, j]
        for i in k+1:n; B[i, j] -= L[i, k] * b; end
    end
end

function _fwd_unit!(B::AbstractMatrix{BigFloat}, L::AbstractMatrix{BigFloat}, cols)
    n = size(L, 1); nb = BigFloat(; precision=_prec(B))
    @inbounds for j in cols, k in 1:n
        mpfr_neg!(nb, B[k, j])
        for i in k+1:n; x = B[i, j]; mpfr_fma!(x, L[i, k], nb, x); end
    end
end

"""
    trsm_upper!(B, U; leaf=0) -> B

B ← U⁻¹ B for upper triangular U (the lower triangle is not read). `leaf` as in `trsm_lower_unit!`. With more than one
column of B and column maxima of U spread over more than `_LU_SOLVE_SCALE_SPREAD` bits, solves (U D⁻¹) Y = B, X = D⁻¹ Y
with exact powers of 2 (`_trsm_upper_scaled!`).
"""
function trsm_upper!(B::AbstractMatrix{T}, U::AbstractMatrix{T}; leaf::Int=0) where {T}
    _bf_outer(B) && return _bf_entry(() -> trsm_upper!(B, U; leaf), B)
    leaf == 0 && (leaf = _trsm_leaf(T, size(B, 2)))
    n = _trsm_check(B, U, leaf)
    n == 0 && return B
    _trsm_upper_scaled!(B, U, leaf)
end

# The recursion of `trsm_upper!` (U as given; also the diagonal blocks of the residue form).
function _trsm_upper!(B::AbstractMatrix{T}, U::AbstractMatrix{T}, leaf::Int) where {T}
    n = size(U, 1)
    n == 0 && return B
    _trsm_res_use(B, n) && return _trsm_res!(B, U, true, leaf)      # many columns: residue form (trsm_res.jl)
    if n <= leaf
        f = cols -> _bwd_upper!(B, U, cols)
        Threads.nthreads() == 1 || n * n * size(B, 2) < _MIN_WORK ? f(axes(B, 2)) : _foreach_chunk(f, axes(B, 2))
        return B
    end
    h = n ÷ 2
    B1 = view(B, 1:h, :); B2 = view(B, h+1:n, :)
    _trsm_upper!(B2, view(U, h+1:n, h+1:n), leaf)
    _gemm!(B1, view(U, 1:h, h+1:n), B2; sub=true)
    _trsm_upper!(B1, view(U, 1:h, 1:h), leaf)
    B
end

function _bwd_upper!(B::AbstractMatrix, U, cols)
    n = size(U, 1)
    @inbounds for j in cols, k in n:-1:1
        b = B[k, j] / U[k, k]; B[k, j] = b
        for i in 1:k-1; B[i, j] -= U[i, k] * b; end
    end
end

function _bwd_upper!(B::AbstractMatrix{BigFloat}, U::AbstractMatrix{BigFloat}, cols)
    n = size(U, 1); nb = BigFloat(; precision=_prec(B))
    @inbounds for j in cols, k in n:-1:1
        x = B[k, j]; mpfr_div!(x, x, U[k, k]); mpfr_neg!(nb, x)
        for i in 1:k-1; y = B[i, j]; mpfr_fma!(y, U[i, k], nb, y); end
    end
end
