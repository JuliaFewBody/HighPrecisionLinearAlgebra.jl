# Symmetric eigendecomposition and SVD refined from Float64 LAPACK results to extended precision with matrix products
# only (Ogita–Aishima). Each iteration squares the error and costs about four matrix products (Ozaki scheme).
#
# Symmetric (generalized) problem A x = λ B x (B = I allowed): from X̂, R = I − X̂ᵀ B X̂, S = X̂ᵀ A X̂, λ̃ᵢ = sᵢᵢ / (1 − rᵢᵢ),
#   eᵢⱼ = (sᵢⱼ + λ̃ⱼ rᵢⱼ) / (λ̃ⱼ − λ̃ᵢ) if |λ̃ᵢ − λ̃ⱼ| > δ, otherwise (and on the diagonal) rᵢⱼ / 2; X ← X̂ (I + E).
#   δ = 2(‖S − D̃‖ + ‖A‖‖R‖). Eigenvalues closer than δ form clusters; after the update, each cluster is rotated by
#   solving the small problem on its columns (shifted and rescaled) with the same method.
# SVD A = U Σ Vᵀ (square): R = I − ÛᵀÛ, S = I − V̂ᵀV̂, T = ÛᵀAV̂, σ̃ᵢ = tᵢᵢ / (1 − (rᵢᵢ + sᵢᵢ)/2),
#   (fᵢⱼ, gᵢⱼ) solve −σⱼ f + σᵢ g = −tᵢⱼ − σⱼ rᵢⱼ, σᵢ f − σⱼ g = −tⱼᵢ − σⱼ sᵢⱼ; U ← Û(I + F), V ← V̂(I + G).
#   Rectangular matrices go through a QR factorization first.

# Column reductions over threads for the O(n²) steps of the refinements (one thread took as long as a product for
# BigFloat at n = 300, 2026-12-12): f(column j) for each j, combined with op.
# The threads compute the f(j) only; they are folded in column order as with 1 thread, so the result has the same bits
# for any thread count (2026-12-12 21:02). Before, each thread's chunk was summed apart:
# the norms differed by 1–8 ulps between 1 and 4 threads, and a cluster of 64 or more values (whose problem is scaled by
# `_frob(C)` and has its own norms) gave other λ and X bits (graded values 10^(−k/2), n = 80; same iterations).
function _colreduce(f, op, A::AbstractMatrix, init::Float64)
    n = size(A, 2)
    (_nthreads() == 1 || length(A) < 4096) && return foldl(op, (f(j) for j in 1:n); init)
    v = Vector{Float64}(undef, n)
    @_threads for j in 1:n
        v[j] = f(j)
    end
    foldl(op, v; init)
end
_frob(A) = _nearest(A) ? _frob(_f64, A) : _frob(Float64, A)
_frob(f::F, A) where {F} = sqrt(_colreduce(j -> _colsq(f, view(A, :, j)), +, A, 0.0))
_colsq(f::F, v) where {F} = sum(x -> abs2(f(x)), v; init=0.0)
_maxabs(A) = _nearest(A) ? _maxabs(_f64, A) : _maxabs(Float64, A)
_maxabs(f::F, A) where {F} = _colreduce(j -> maximum(x -> abs(f(x)), view(A, :, j); init=0.0), max, A, 0.0)

# Float64(x) for BigFloat x from the exponent and the top limb (the lower limbs only for a tie): the bits of
# `Float64(x)` under round to nearest, 8.1 instead of 13.4 ns per element (512 bits, n = 1000, 2026-12-12 22:05,
# design/t1_eigen.md). Out of the normal range (and zero, Inf, NaN): `Float64`.
_f64(x) = Float64(x)
@inline function _f64(x::BigFloat)
    e = x.exp
    -1021 <= e <= 1023 || return Float64(x, Base.MPFR.MPFRRoundNearest)
    d = getfield(x, :d); nl = (x.prec + 63) >> 6
    hi = GC.@preserve d begin
        p = Ptr{UInt64}(Base.unsafe_convert(Ptr{UInt64}, d) + Base.MPFR.offset_p)
        top = unsafe_load(p, nl); h = top >> 11; r = top & 0x7ff
        r > 0x400 || r == 0x400 && (isodd(h) || _anylimb(p, nl - 1)) ? h + 1 : h
    end
    u = (UInt64(e + 1022) << 52) + (hi - (UInt64(1) << 52))       # hi = 2^53 carries into the exponent
    reinterpret(Float64, x.sign < 0 ? u | (UInt64(1) << 63) : u)
end
@inline _anylimb(p, k) = any(i -> unsafe_load(p, i) != 0, 1:k)
# A/B switch (22:05): `_f64` in the norms, max|E| in the E tiles, ‖R‖ (and ‖S‖) in the pass of I − G. Off: as before.
const _EIG_FAST = Ref(true)
"`_f64` gives `Float64`'s bits: BigFloat under round to nearest (the norms of the refinements)."
_nearest(A::AbstractArray{BigFloat}) = _EIG_FAST[] && Base.MPFR.rounding_raw(BigFloat) == Base.MPFR.MPFRRoundNearest
_nearest(A) = false
_nearest(A::AbstractArray{<:Complex}) = true                    # `_f64` for the norms: `ComplexF64`
_f64(z::Complex) = ComplexF64(z)
_ct(A) = permutedims(A)
_ct(A::AbstractMatrix{<:Complex}) = _cx_setall!((i, j) -> conj(A[j, i]), similar(A, size(A, 2), size(A, 1)))

_mT(A, B) = mul_ozaki(_ct(A), B)                        # AᵀB (the transpose only shares elements), AᴴB for complex elements

_tofloat64(A) = Float64.(A)
_tofloat64(A::AbstractMatrix{<:Complex}) = ComplexF64.(A)
_selfadjoint(A) = Symmetric(A)
_selfadjoint(A::AbstractMatrix{<:Complex}) = Hermitian(A)

_convert_like(::Type{T}, X::AbstractMatrix{<:Union{Float64,ComplexF64}}, prec) where {T} =
    T === BigFloat ? BigFloat[BigFloat(x; precision=prec) for x in X] : T.(X)

_prec_of(A::AbstractMatrix{BigFloat}) = _prec(A)

_prec_of(A) = 0

_eps_of(A::AbstractMatrix{BigFloat}) = 2.0^(-_prec(A))

_eps_of(A::AbstractMatrix{T}) where {T} = Float64(eps(real(T)))

"I − G as a new matrix."
function _I_minus(G::AbstractMatrix)                    # I − G, threaded over columns
    R = similar(G)
    @_threads for j in axes(G, 2)
        @inbounds for i in axes(G, 1); R[i, j] = i == j ? 1 - G[i, j] : -G[i, j]; end
    end
    R
end

# The off-diagonal sum directly: ‖S‖² − Σ Sᵢᵢ² cancels in Float64 once the off-diagonal part is below 1e−8‖S‖, which
# made δ about 1e−6 instead of 1e−24 in the second iteration (more clusters and fewer corrections than needed, 2026-12-12).
_offdiag_frob(S) = _nearest(S) ? _offdiag_frob(_f64, S) : _offdiag_frob(Float64, S)
_offdiag_frob(f::F, S) where {F} = sqrt(_colreduce(j -> sum(i -> i == j ? 0.0 : abs2(f(S[i, j])), axes(S, 1); init=0.0), +, S, 0.0))

# (C + Cᵀ)/2, threaded over columns and computed once per pair (the generic broadcast took as long as a product for
# Float64x4 at n = 300, 2026-12-12). `half` halves a value; svd_refine uses the default `/ 2`.
_div2(x) = x / 2
# Exact halving for eigen_refine: `* 0.5` halves each limb of a MultiFloat (`/ 2` is a full division, 28 ns in x4, 2.9 times
# slower in `_sym`, design/t1_eigen.md 18:58). BigFloat keeps `/ 2` (mpfr_div_si; `* 0.5` made a BigFloat 0.5 each time).
_half(x::BigFloat) = x / 2
_half(x) = x * 0.5
function _sym(C::AbstractMatrix{T}, half::F=_div2) where {T,F}
    n = LinearAlgebra.checksquare(C); S = similar(C)
    @_threads for j in 1:n
        @inbounds for i in 1:j
            x = i == j ? T(_re(C[i, i])) : half(C[i, j] + conj(C[j, i]))
            S[i, j] = x
            i == j || (S[j, i] = T === BigFloat ? copy(x) : conj(x))
        end
    end
    S
end

"""
Index sets (size ≥ 2) of eigenvalues chained by gaps ≤ δ when sorted. τ < Inf (`svd_refine`, 22:05): two values are also
apart when their gap at the values' precision is > max(δ, τ). Values 1.25e−16 apart round to one Float64, and with
δ = 6e−31 they were taken as a cluster in every iteration (Float64x4, BigFloat; design/t1_svd.md 21:33).
"""
function _clusters(λ::AbstractVector, δ::Float64, τ::Float64=Inf)
    isempty(λ) && return Vector{Vector{Int}}()
    p = sortperm(Float64.(λ)); cl = Vector{Vector{Int}}(); cur = [p[1]]
    τ < Inf && return _clusters_full(λ, δ, max(δ, τ), p)
    for k in 2:length(p)
        if Float64(λ[p[k]]) - Float64(λ[p[k-1]]) <= δ
            push!(cur, p[k])
        else
            length(cur) > 1 && push!(cl, cur); cur = [p[k]]
        end
    end
    length(cur) > 1 && push!(cl, cur)
    cl
end

# Chained in the values' order (its Float64 values are those of p's order, so the splits by Float64 gaps are the same);
# each set in the order of p, as without τ.
function _clusters_full(λ, δ, τ, p)
    q = sortperm(λ); id = zeros(Int, length(λ)); g = 1; id[q[1]] = 1
    for k in 2:length(q)
        a = λ[q[k-1]]; b = λ[q[k]]
        (Float64(b) - Float64(a) > δ || Float64(b - a) > τ) && (g += 1)
        id[q[k]] = g
    end
    sets = [Int[] for _ in 1:g]
    for i in p; push!(sets[id[i]], i); end
    filter!(c -> length(c) > 1, sets)
end

"λᵢ = xᵢᵀ A xᵢ / xᵢᵀ B xᵢ for the columns of X."
function _rayleigh!(λ, A, B, X)
    AX = mul_ozaki(A, X); BX = B === nothing ? X : mul_ozaki(B, X)
    @_threads for i in axes(X, 2)
        s = zero(λ[1]); r = zero(s)
        for k in axes(X, 1); s += _re(conj(X[k, i]) * AX[k, i]); r += _re(conj(X[k, i]) * BX[k, i]); end
        λ[i] = s / r
    end
    λ
end

"Replace columns J of X by X_J W."
function _rotate_cols!(X, J, W)
    XJ = mul_ozaki(X[:, J], W)
    for (c, j) in enumerate(J), i in axes(X, 1); X[i, j] = XJ[i, c]; end
    X
end

"""
max(1, nA / g) for the smallest gap g > δ between consecutive values: a correction of size c leaves an error of about
c² times this, since the corrections divide by the gaps (2026-12-12, benchmark/factor/eigen_cluster.jl).
"""
function _gap_factor(vals, δ, nA, τ::Float64=Inf)       # τ: as in `_clusters`
    if τ < Inf
        w = sort(vals); v = Float64.(w); τ = max(δ, τ)
    else
        v = sort!(Float64.(vals))
    end
    g = Inf
    for i in 2:length(v)
        d = v[i] - v[i-1]
        if d > δ
            g = min(g, d)
        elseif τ < Inf
            d = Float64(w[i] - w[i-1]); d > τ && (g = min(g, d))
        end
    end
    isfinite(g) && g > 0 ? max(1.0, nA / g) : 1.0
end

"""
Steps X ← X (I + R/2), R = I − Xᵀ B X, until ‖R‖ ≤ tol (at most 4; each takes Xᵀ B X − I to about ‖R‖²): restores the
orthogonality without rotating the columns. The last steps of `eigen_refine` when its corrections leave X less orthogonal.
"""
function _orth_steps(X, B, tol)
    for _ in 1:4
        BX = B === nothing ? X : mul_ozaki(B, X)
        R = _I_minus(_mT(X, BX)); nR = _frob(R)
        nR <= tol && break
        R = _sym(R, _half)
        for j in axes(R, 2), i in axes(R, 1); R[i, j] = _half(R[i, j]); end
        Xn = fresh(X); gemm_ozaki!(Xn, X, R); X = Xn
        nR^2 <= tol && break                            # the step left about ‖R‖²: no need to look again
    end
    X
end

# (01:36, design/t1_svd.md) Sort the returned λ at their own precision (A/B switch; off: by their Float64 values, as
# before), as `_SVD_SORTFULL`. Values equal in Float64 kept the order of their columns and came back descending: equal
# values (3 ones and 4 of 1.25, n = 60; Float64x2, BigFloat 512 and 212), Float64x2 pairs 3u‖A‖ apart, and pairs 0.3τ
# apart with an X0 whose two columns are swapped (Float64x4, BigFloat). `eigen`, `eigvals` re-sort (the same bits). Depth 0
# only: the order of a cluster problem is that of its caller's rotation.
const _EIG_SORTFULL = Ref(true)

# Every iteration solves its clusters again, and these solve theirs: a spectrum clustered at many scales (Hilbert matrix
# + 5I) took more than 1000 nested problems at n = 60. After this many, `eigen_refine` starts again from `_eigen_start`.
const _EIG_MAX_NESTED = 48

# The refinements start in Float64 and estimate errors with it, squares included. A matrix whose largest element is far from 1 is therefore
# multiplied by a power of 2 first, which is exact, and the values are multiplied back.
_exponent(x::Real) = iszero(x) ? typemin(Int) : Int(exponent(x))
_exponent(x::Complex) = max(_exponent(real(x)), _exponent(imag(x)))
"The power of 2 to divide A by; 0 if the elements are of moderate size (or not finite)."
function _scale_exponent(A)
    all(isfinite, A) || return 0
    e = maximum(_exponent, A; init=typemin(Int)); e == typemin(Int) || abs(e) <= 60 ? 0 : 2 * (e ÷ 2)
end
_times_pow2(x::Real, e::Int) = ldexp(x, e)
_times_pow2(x::MultiFloat{Float64}, e::Int) = x * 2.0^(e ÷ 2) * 2.0^(e - e ÷ 2)
_times_pow2(x::Complex, e::Int) = Complex(_times_pow2(real(x), e), _times_pow2(imag(x), e))
_times_pow2(A::AbstractArray, e::Int) = map(x -> _times_pow2(x, e), A)

"Eigenvectors of A x = λ B x in full precision by the direct method: a start for `eigen_refine` that has no clusters left."
function _eigen_start(A, B)
    B === nothing && return _eigen_direct(copy(A)).vectors
    L = cholesky(_selfadjoint(copy(B))).L
    C = L \ Matrix((L \ A)')                             # L⁻¹ A L⁻ᵀ
    L' \ _eigen_direct(_sym(C, _half)).vectors
end
_eigen_direct(A) = eigen_mt(Symmetric(A))
_eigen_direct(A::AbstractMatrix{<:Complex}; kw...) = GenericLinearAlgebra._eigen!(Hermitian(A); kw...)

"""
    eigen_refine(A[, B]; X0=nothing, maxit=30, verbose=false) -> (λ, X, info)

Eigendecomposition A X = B X Λ (Xᵀ B X = I) of symmetric A (and symmetric positive definite B) in the precision of the
element type (BigFloat, Float64x4, …). The start is Float64 LAPACK (or X0); each matrix-product iteration squares the error.
Eigenvalues that Float64 cannot separate are refined per cluster as a small problem; when that takes too many of them, the
start is computed again by the direct method in full precision. λ is ascending.
info = (iters, clusters = largest number of clusters handled, corr = size of the last correction).
BigFloat: λ and X have the precision of A's elements, whatever `precision(BigFloat)` is (since 2026-12-12).
"""
function eigen_refine(A::AbstractMatrix{T}, B::Union{Nothing,AbstractMatrix{T}}=nothing;
                      X0=nothing, maxit::Int=30, verbose::Bool=false, depth::Int=0,
                      nested::Union{Nothing,Base.RefValue{Int}}=nothing) where {T}
    T === BigFloat && _prec(A) != precision(BigFloat) &&
        return _at_prec(() -> eigen_refine(A, B; X0, maxit, verbose, depth, nested), A)
    n = LinearAlgebra.checksquare(A); prec = _prec_of(A); u = _eps_of(A)
    B === nothing || size(B) == (n, n) || throw(DimensionMismatch("B is $(size(B)), A is $n × $n"))
    X0 === nothing || size(X0) == (n, n) || throw(DimensionMismatch("X0 is $(size(X0)), A is $n × $n"))
    n == 0 && return (real(T)[], _zeros_like(A, 0, 0), (iters=0, clusters=0, corr=0.0))
    ea = _scale_exponent(A); eb = B === nothing ? 0 : _scale_exponent(B)
    if ea != 0 || eb != 0
        λ1, X1, info1 = eigen_refine(_times_pow2(A, -ea), B === nothing ? nothing : _times_pow2(B, -eb); X0=X0 === nothing ? nothing : _times_pow2(X0, eb ÷ 2), maxit, verbose, depth, nested)
        return _times_pow2(λ1, ea - eb), eb == 0 ? X1 : _times_pow2(X1, -eb ÷ 2), info1
    end
    nA = _frob(A)
    if X0 === nothing
        A64 = _selfadjoint(_tofloat64(A))
        F = B === nothing ? eigen(A64) : eigen(A64, _selfadjoint(_tofloat64(B)))
        X = _convert_like(T, F.vectors, prec)
    else          # BigFloat: X0's elements at A's precision (`fresh` keeps theirs since 12-12 15:28; review 12-12 afternoon B1)
        X = T === BigFloat ? BigFloat[_bf_copy(x, prec) for x in X0] : fresh(X0)
    end
    λ = [zero(_re(A[1, 1])) for _ in 1:n]; iters = 0; ncl = 0; corr = Inf; prev = Inf
    nA == 0 && return (λ, X, (iters=0, clusters=0, corr=0.0))
    top = nested === nothing; count = top ? Ref(0) : nested      # the nested problems of the outermost call
    # BigFloat: R, S, E, the next X and the product outputs are work arrays made once and overwritten in place
    # (design/t1_eigen.md 20:28); other element types: new arrays as before.
    w = T === BigFloat ? _eig_work(prec, n, B !== nothing) : nothing
    for it in 1:maxit
        iters = it
        if w === nothing
            BX = B === nothing ? X : mul_ozaki(B, X)
            R = _I_minus(_mT(X, BX))
            S = _sym(_mT(X, mul_ozaki(A, X)), _half)    # exactly symmetric, so that eᵢⱼ + eⱼᵢ = rᵢⱼ keeps X orthogonal
        else
            R, S, nR = _eig_RS!(w, A, B, X)
        end
        for i in 1:n; λ[i] = _re(S[i, i]) / (1 - _re(R[i, i])); end
        (w === nothing || nR === nothing) && (nR = _frob(R))
        δ = 2 * (_offdiag_frob(S) + nA * nR)
        fast = _EIG_FAST[]                              # max|E| from the E tiles (the same maximum)
        E, corr = w === nothing ? _eig_E(S, R, λ, δ, n, fast) : _eig_E!(w.AX, S, R, λ, δ, n, fast)   # AX: not read after S
        fast || (corr = _maxabs(E))
        cl = depth < 8 && δ > 64 * n * u * nA ? _clusters(λ, δ) : Vector{Vector{Int}}()   # no clusters at the rounding level
        if w === nothing
            Xn = fresh(X); gemm_ozaki!(Xn, X, E); X = Xn
        else
            Xn = _bf_step!(w.Xn, X, E); w.Xn = X; X = Xn
        end
        for J in cl                                     # rotate within each cluster using its updated columns
            XJ = X[:, J]
            SJ = _mT(XJ, mul_ozaki(A, XJ)); BJ = _mT(XJ, B === nothing ? XJ : mul_ozaki(B, XJ))
            μ0 = sum(λ[J]) / length(J)
            C = SJ - μ0 * BJ
            sc = _frob(C)
            sc <= 16 * u * nA && continue               # degenerate: any basis will do
            count[] += 1
            μ, W, _ = eigen_refine(_sym(C * real(T)(1 / sc), _half), _sym(BJ, _half); maxit, depth=depth + 1, nested=count)
            count[] > _EIG_MAX_NESTED && break
            _rotate_cols!(X, J, W)
            for (c, j) in enumerate(J); λ[j] = μ0 + sc * μ[c]; end    # the columns of J are reordered with the sub-solution
        end
        ncl = max(ncl, length(cl))
        if count[] > _EIG_MAX_NESTED && !isempty(cl)
            top || return (λ, X, (iters=iters, clusters=ncl, corr=corr))      # not finished: the outermost call starts again
            verbose && println("  more than $_EIG_MAX_NESTED nested problems: start again from the direct method")
            count[] = typemin(Int)                                            # only once
            λ, X, info = eigen_refine(A, B; X0=_late(_eigen_start, A, B), maxit, verbose, depth, nested=count)
            return (λ, X, (iters=it + info.iters, clusters=max(ncl, info.clusters), corr=info.corr))
        end
        verbose && @printf("  iteration %d: max|E| = %.2e, ‖R‖ = %.2e, δ = %.2e, clusters %d\n", it, corr, nR, δ, length(cl))
        # The error after this correction is about corr² · ‖A‖/gap (the corrections divide by the gaps between the values
        # treated as separate): stopping at corr² alone left eigenvalues 1e−10 apart at 1e−60 instead of 1e−64 in Float64x4.
        if isempty(cl) && corr^2 * _gap_factor(λ, δ, nA) <= 64 * n * u || corr <= 64 * n * u
            # This update leaves Xᵀ B X − I at about ‖E‖² (up to 64nu by the rule above): steps X (I + R/2) when that
            # can be above nu (design/t1_eigen.md 19:58).
            corr^2 * n > u && _frob(E)^2 > n * u && (X = _orth_steps(X, B, n * u))
            break
        end
        # corr no longer falls: it is rounding noise divided by eigenvalue gaps that cannot be resolved better
        if it >= 3 && corr > prev / 16
            # Rotating by noise of size corr leaves Xᵀ B X − I at about corr² (Float64x2, eigenvalues 1 … 1e−40, plain
            # products: corr 2e−4 in the 6th iteration and orthogonality 3e24 u before; design/t1_eigen.md 19:58).
            nR <= 64 * n * u && (corr^2 * n > u && (X = _orth_steps(X, B, n * u)); break)
            isempty(cl) || (prev = corr; continue)        # (a cluster was handled: go on, as before)
            # The noise rotations leave Xᵀ B X − I at about corr², above u when the products round at u‖A‖ and gaps are below
            # √u‖A‖ (Float64x4, eigenvalues 1 … 1e−40, plain products: 30 iterations and orthogonality 4e7 u before; T8,
            # docs/design/t8_eigen_x4_graded.md). One step X ← X (I + R/2) with the new R restores it without rotating.
            X = _orth_steps(X, B, n * u)
            break
        end
        prev = corr
    end
    w === nothing ? _rayleigh!(λ, A, B, X) : _rayleigh!(λ, A, B, X, w)   # final values from the final vectors
    p = _EIG_SORTFULL[] && depth == 0 ? sortperm(λ) : sortperm(Float64.(λ))     # stable
    λ[p], X[:, p], (iters=iters, clusters=ncl, corr=corr)
end

"E of `eigen_refine` as a new matrix (element types other than BigFloat)."
_eig_E(S, R, λ, δ, n, mx::Bool=false) = _eig_E_tiles!(similar(S), S, R, λ, δ, n, nothing, mx)

# Upper triangle only; the lower by eⱼᵢ = rᵢⱼ − eᵢⱼ (one division per pair: BigFloat 267 → 126 ns per element,
# design/t1_eigen.md 18:58).
# By _E_TILE × _E_TILE tiles (2026-12-12 21:33, design/t1_eigen.md), as `_svd_fg!`: pair i < j writes row j (eⱼᵢ) as
# well as column j, and by whole columns each row element was a cache miss. The gap test uses the Float64 values made
# once (two conversions per pair before). Threads take the tile columns t and nb + 1 − t (equal work). Each entry is
# computed by the same operations as before, so the bits do not change.
const _E_TILE = 32
# With mx, also max|Float64(eᵢⱼ)| over all entries (as `_maxabs(E)`; the maximum does not depend on the order), else 0.
function _eig_E_tiles!(E, S, R, λ, δ, n, prec, mx::Bool=false)
    b = _E_TILE; nb = cld(n, b); λf = Float64.(λ); m = zeros(cld(nb, 2))
    @_threads for t in 1:cld(nb, 2)
        w = prec === nothing ? nothing : (BigFloat(; precision=prec), BigFloat(; precision=prec))
        m[t] = _eig_E_tile!(E, S, R, λ, λf, δ, t, b, n, w, mx)
        nb + 1 - t != t && (m[t] = max(m[t], _eig_E_tile!(E, S, R, λ, λf, δ, nb + 1 - t, b, n, w, mx)))
    end
    E, maximum(m; init=0.0)
end

"The pairs i ≤ j of the columns j of tile column J, by tiles of rows."
function _eig_E_tile!(E, S, R, λ, λf, δ, J, b, n, w, mx)
    js = (J - 1) * b + 1:min(J * b, n); m = 0.0
    for I in 1:J, j in js
        is = (I - 1) * b + 1:min(I * b, j)
        _eig_E_col!(E, S, R, λ, λf, δ, j, is, w)
        mx && (m = max(m, _eig_E_max(E, j, is)))
    end
    m
end

"max |Float64(eᵢⱼ)|, |Float64(eⱼᵢ)| for i in is (while the tile is in the cache)."
function _eig_E_max(E, j, is)
    m = 0.0
    @inbounds for i in is
        m = max(m, abs(_f64(E[i, j]))); i == j || (m = max(m, abs(_f64(E[j, i]))))
    end
    m
end

function _eig_E_col!(E, S, R, λ, λf, δ, j, is, ::Nothing)
    @inbounds for i in is
        if i != j && abs(λf[j] - λf[i]) > δ
            e = (S[i, j] + λ[j] * R[i, j]) / (λ[j] - λ[i])
            E[i, j] = e; E[j, i] = conj(R[i, j] - e)
        else
            E[i, j] = _half(R[i, j]); i == j || (E[j, i] = _half(R[j, i]))
        end
    end
end

# ---- BigFloat work arrays of eigen_refine and svd_refine (2026-12-12 20:28, design/t1_eigen.md) ----
# Before, each iteration made about 10 n² new BigFloats in eigen_refine (product outputs, I − G, (C + Cᵀ)/2, E, `fresh`
# and the renewal at gemm_ozaki!'s entry) and 12 n² in svd_refine; at M = 2000 (512 bits) the GC took 7.5 of 38.6 s
# (eigen, 1 thread). Here the arrays are made once (elements at the working precision, distinct objects) and
# overwritten with MPFR's in-place operations, in the same operations and order as the code for other types: the same bits.
# All of this runs at precision(BigFloat) = the elements' precision (`_at_prec` at the entries).

"m × n BigFloats of precision prec, distinct objects (values unset)."
_bf_mat(prec, m, n) = BigFloat[BigFloat(; precision=prec) for _ in 1:m, _ in 1:n]

"Apply f to each element of C (in place), threaded over columns."
function _bf_each!(f::F, C::Matrix{BigFloat}) where {F}
    @_threads for j in axes(C, 2)
        @inbounds for i in axes(C, 1); f(C, i, j); end
    end
    C
end

"""
Whether `_mul_into!` and `_bf_step!` let the reconstruction write C (`_CRT_FROM`) instead of filling C with +0 or a copy
of X first (same bits; at M = 2000, 512 bits, 1 thread the fills took 0.107 + 0.049 s an iteration). Switch for comparisons.
2026-12-12 23:02 (M6, quiet, products of one iteration, inputs of 53 bits): M = 1000 / 2000 1 thread 0.417 → 0.395 s,
1.744 → 1.659 s; 4 threads 0.165 → 0.153 s, 0.725 → 0.680 s.
"""
const _BF_NOFILL = Ref(true)

"C ← A B into C's elements (as from +0), the bits of `mul_ozaki(A, B)` when C has A[1, 1]'s precision."
function _mul_into!(C::Matrix{BigFloat}, A::AbstractMatrix{BigFloat}, B::AbstractMatrix{BigFloat})
    _BF_NOFILL[] && return (_bf_inside(() -> Base.ScopedValues.with(() -> _gemm!(C, A, B), _CRT_FROM => 0)); C)
    _bf_each!((C, i, j) -> _mpfr_zero!(C[i, j]), C)
    _bf_inside(() -> _gemm!(C, A, B))
    C
end

"Xn ← X + X E in Xn's elements: `Xn = fresh(X); gemm_ozaki!(Xn, X, E)` without new objects (or the copy of X)."
function _bf_step!(Xn::Matrix{BigFloat}, X::Matrix{BigFloat}, E::Matrix{BigFloat})
    _BF_NOFILL[] && return (_bf_inside(() -> Base.ScopedValues.with(() -> gemm_ozaki!(Xn, X, E), _CRT_FROM => X)); Xn)
    _bf_each!((C, i, j) -> mpfr_set!(C[i, j], X[i, j]), Xn)
    _bf_inside(() -> gemm_ozaki!(Xn, X, E))
    Xn
end

"`_I_minus` in place: G ← I − G."
_I_minus!(G::Matrix{BigFloat}) =
    _bf_each!((G, i, j) -> (x = G[i, j]; i == j ? _mpfr_si_sub!(x, 1, x) : _mpfr_neg!(x, x)), G)

"""
`_I_minus!(G)` and `_frob(G)` of the result in one pass (22:05): the column sums in s, in the same order and folded in
column order as `_frob`, so the same Float64. Before, `_frob` read G again (BigFloat 512, M = 2000: 0.06 s an iteration).
"""
function _I_minus_frob!(G::Matrix{BigFloat}, s::Vector{Float64})
    @_threads for j in axes(G, 2)
        a = 0.0
        @inbounds for i in axes(G, 1)
            x = G[i, j]; i == j ? _mpfr_si_sub!(x, 1, x) : _mpfr_neg!(x, x); a += _f64(x)^2
        end
        s[j] = a
    end
    sqrt(foldl(+, s; init=0.0))
end

"""
`_I_minus_frob!` for other element types (`svd_refine`, 22:58): G ← I − G in place and ‖G‖ by the column sums of
`_frob` (the same order, so the same Float64), instead of a new I − G and two more passes.
"""
function _I_minus_frob!(G::AbstractMatrix, s::Vector{Float64}=zeros(size(G, 2)))
    @_threads for j in axes(G, 2)
        a = 0.0
        @inbounds for i in axes(G, 1)
            x = i == j ? 1 - G[i, j] : -G[i, j]; G[i, j] = x; a += abs2(_f64(x))
        end
        s[j] = a
    end
    sqrt(foldl(+, s; init=0.0))
end

"`_sym(C, _half)` in place for BigFloat: C[i, j] = C[j, i] = (C[i, j] + C[j, i]) / 2 (each pair by the task of column max(i, j))."
function _sym!(C::Matrix{BigFloat})
    n = LinearAlgebra.checksquare(C)
    @_threads for j in 1:n
        @inbounds for i in 1:j-1
            x = C[i, j]; _mpfr_add!(x, x, C[j, i]); _mpfr_div_si!(x, x, 2); mpfr_set!(C[j, i], x)
        end
    end
    C
end

mutable struct _EigWork
    Xt::Matrix{BigFloat}     # Xᵀ (X's elements)
    R::Matrix{BigFloat}; S::Matrix{BigFloat}; BX::Matrix{BigFloat}
    AX::Matrix{BigFloat}     # A X, then E (AX is not read after S = sym(Xᵀ AX); 2026-12-12 21:33, as F into AV in svd_refine)
    Xn::Matrix{BigFloat}     # the next X (swapped with X after each update)
    s::Vector{Float64}       # column sums of `_I_minus_frob!`
end

_eig_work(prec, n, hasB::Bool) = _EigWork(Matrix{BigFloat}(undef, n, n), _bf_mat(prec, n, n), _bf_mat(prec, n, n),
    hasB ? _bf_mat(prec, n, n) : _bf_mat(prec, 0, 0), _bf_mat(prec, n, n), _bf_mat(prec, n, n), zeros(n))

"R = I − Xᵀ B X and S = sym(Xᵀ A X) of `eigen_refine` into w.R, w.S, and ‖R‖ (nothing if `_nearest` is off)."
function _eig_RS!(w::_EigWork, A, B, X)
    permutedims!(w.Xt, X, (2, 1))
    BX = B === nothing ? X : _mul_into!(w.BX, B, X)
    nR = _nearest(X) ? _I_minus_frob!(_mul_into!(w.R, w.Xt, BX), w.s) : (_I_minus!(_mul_into!(w.R, w.Xt, BX)); nothing)
    _mul_into!(w.AX, A, X)
    _sym!(_mul_into!(w.S, w.Xt, w.AX))
    w.R, w.S, nR
end

"`_eig_E` into E's elements (BigFloat), the same operations."
_eig_E!(E::Matrix{BigFloat}, S, R, λ, δ, n, mx::Bool=false) = _eig_E_tiles!(E, S, R, λ, δ, n, precision(BigFloat), mx)

function _eig_E_col!(E, S, R, λ, λf, δ, j, is, w::NTuple{2,BigFloat})
    x, y = w
    @inbounds for i in is
        if i != j && abs(λf[j] - λf[i]) > δ
            # e = (S[i, j] + λ[j] R[i, j]) / (λ[j] − λ[i]); E[j, i] = R[i, j] − e
            _mpfr_mul!(x, λ[j], R[i, j]); _mpfr_add!(x, S[i, j], x); _mpfr_sub!(y, λ[j], λ[i])
            _mpfr_div!(E[i, j], x, y); _mpfr_sub!(E[j, i], R[i, j], E[i, j])
        else
            _mpfr_div_si!(E[i, j], R[i, j], 2); i == j || _mpfr_div_si!(E[j, i], R[j, i], 2)
        end
    end
end

"`_rayleigh!` with the products into w and the sums in place (BigFloat)."
function _rayleigh!(λ, A, B, X, w::_EigWork)
    AX = _mul_into!(w.AX, A, X); BX = B === nothing ? X : _mul_into!(w.BX, B, X)
    prec = precision(BigFloat)
    @_threads for i in axes(X, 2)
        s = BigFloat(0; precision=prec); r = BigFloat(0; precision=prec); t = BigFloat(; precision=prec)
        @inbounds for k in axes(X, 1)
            _mpfr_mul!(t, X[k, i], AX[k, i]); _mpfr_add!(s, s, t)
            _mpfr_mul!(t, X[k, i], BX[k, i]); _mpfr_add!(r, r, t)
        end
        λ[i] = s / r
    end
    λ
end

eigen_refine(A::Symmetric; kw...) = eigen_refine(Matrix(A); kw...)

# The F, G step of `svd_refine` (2026-12-12 18:58, design/t1_svd.md). For i ≠ j with separated σ:
#   F_ij = (σj T_ij + σj² R_ij + σi T_ji + σi σj S_ij) / d,  G_ij = (σj T_ji + σj² S_ij + σi T_ij + σi σj R_ij) / d,
#   d = σj² − σi² (d_ji = −d_ij). Per pair i < j: 1/d once, σi σj once, and a = σj T_ij + σi T_ji (in F_ij and F_ji),
# c = σj T_ji + σi T_ij (in G_ij and G_ji): 17 products and 1 reciprocal for 4 entries instead of 28 products and 4
# divisions. Other entries: R_ij / 2, S_ij / 2 as before.
# BigFloat: MPFR in place into a few temporaries per column pair, one new BigFloat per entry (same operations and order
# as the generic method, so the same bits).
# The pairs go by _FG_TILE × _FG_TILE tiles (2026-12-12 21:02, design/t1_svd.md): pair i < j reads and writes row j
# (T_ji, R_ji, S_ji, F_ji, G_ji) as well as column j, and by whole columns each row element was a cache miss (BigFloat
# 512, n = 1000: 986 ns per entry against 630 ns of MPFR work; tiles 687 ns). Threads take the tile columns t and
# nb + 1 − t (equal work). Each entry is computed by the same operations as before, so the bits do not change.
const _FG_TILE = 32
const _SVD_FIX = Ref(true)     # A/B switch for the stall test of `svd_refine` (21:33)
# Gaps at the values' precision in `svd_refine` (pair test of F, G, `_clusters`, `_gap_factor`; A/B switch, 22:05): a
# pair whose Float64 values are within δ is still apart when its gap g at the values' precision is > max(δ, τ), τ =
# √(nu)‖A‖. A pair correction ~ (rounding n u‖A‖)/g leaves UᵀU − I ~ its square, and the next step corrects that again
# by /g, so the corrections settle only when n u‖A‖/g < g/‖A‖. Float64x4 and BigFloat, values 1.25e−16 apart that
# round to one Float64: maxit = 30 → 3–5 iterations. Float64x2 with gaps 1e−20 < τ stays a cluster (as before; with the
# gap alone it went to maxit with orthogonality 1.4e7 u, 21:33).
const _SVD_FULLGAP = Ref(true)
# A/B switch (22:58, design/t1_svd.md), element types other than BigFloat: max|F|, max|G| in the F, G tiles instead of
# two `_maxabs` passes, Uᵀ made once, and R = I − UᵀU, S = I − VᵀV in the products' own arrays with ‖R‖, ‖S‖ in the same
# pass (`_I_minus_frob!`). The same bits. Off: as before. BigFloat keeps the `_maxabs` passes: the maximum in the tiles
# took 22 ms against 12.7 ms for the passes (512 bits, n = 1000, 1 thread). 2026-12-12 23:31 (M6, quiet, `svd!`, alternating):
# 1 thread x2 M = 1000 0.984, x4 M = 1000 / 2000 0.989 / 0.991 the time; 4 threads 0.988, 0.987 / 0.995.
const _SVD_FOLD = Ref(true)
# A/B switch (23:28, design/t1_svd.md): a cluster with n·max σ_J < ‖A‖ goes to the rescaled T_JJ branch even when its
# values are equal. The equal-value branch sets U_J = A V_J / σ, which turns the rounding of A V_J (~u‖A‖) into ~u‖A‖/σ in
# UᵀU − I in every iteration: four ones and three equal values 1e−12 built in the working type (n = 60, 300) went to
# maxit = 30 with ‖UᵀU − I‖ ~1e12 u, and `svd!` fell back (Float64x2, x4, BigFloat). Off: as before.
const _SVD_SMALL = Ref(true)
# A/B switch (23:58, design/t1_svd.md): the cluster eigenproblem is solved for C·T(1/sc) with sc = ‖C‖ in Float64, and
# s_c² = μ0² + μ_c·sc took its eigenvalues back with the rounding of 1/sc (relative ~1e−16). That moved ‖u_c‖ by ~1e−16 sc / μ0²
# in every iteration: two values 0.3τ and τ apart at σ = 1 (n = 60, 300) stopped at ‖UᵀU − I‖ ~1e16 u (Float64x4) and
# ~1e61 u (BigFloat 512) with maxit = 30, and `svd!` fell back. On: μ_c / T(1/sc), the exact inverse of the scaling, when
# that rounding (sc·eps(Float64)) is above the current error μ0²(‖R‖ + ‖S‖) (in the first iterations it is not, and the bits
# stay those of before), at depth 0 only (in the c × c problems of the rotation branch it also fired, for the test matrix of
# 23:28, which converges as before; kept to keep its bits). Off: as before.
const _SVD_UNSCALE = Ref(true)
# (00:34, design/t1_svd.md) On: with `_SVD_UNSCALE` on, μ_c / T(1/sc) always, at every depth (no condition). The c × c
# problems of the rotation branch (depth 1) stopped at maxit = 30 in the same way: three values s, s, s + g with s = 0.01,
# 0.1 and g of 0.3 and 1 times their own τ (Float64x4 ‖UᵀU − I‖ up to 8.6e15 u, BigFloat 512 8.5e60 u, n = 60). Off: the
# condition above (depth 0, rounding above the current error).
const _SVD_UNSCALE_ALL = Ref(true)
# (01:06, design/t1_svd.md) Sort the returned σ at their own precision (A/B switch; off: by their Float64 values, as
# before). Rounding to Float64 is monotone, so values distinct in Float64 keep their order and bits; values equal in Float64
# (pairs τ apart, Float64x4 and BigFloat) came back in the wrong order for direct callers (`svd`, `svd!` re-sort).
# Depth 0 only (below).
const _SVD_SORTFULL = Ref(true)
# With mx, also max(max|f(Fᵢⱼ)|, max|f(Gᵢⱼ)|) over all entries, f as in `_maxabs` (the maximum does not depend on the
# order), else 0.
function _svd_fg!(Fm::AbstractMatrix{T}, Gm::AbstractMatrix{T}, Tt, R, S, σ::AbstractVector, δ, τ=Inf,
                  mx::Bool=false) where {T}
    n = length(σ); b = _FG_TILE; nb = cld(n, b); τ = max(δ, τ)
    σf = Float64.(σ); q = [x * x for x in σ]; m = zeros(cld(nb, 2))
    f = _nearest(Fm) ? _f64 : Float64
    @_threads for t in 1:cld(nb, 2)
        w = _fg_work(T)
        m[t] = _svd_fg_tile!(Fm, Gm, Tt, R, S, σ, q, σf, δ, τ, t, b, w, mx, f)
        nb + 1 - t != t && (m[t] = max(m[t], _svd_fg_tile!(Fm, Gm, Tt, R, S, σ, q, σf, δ, τ, nb + 1 - t, b, w, mx, f)))
    end
    Fm, Gm, maximum(m; init=0.0)
end

"The pairs i < j (and the diagonal) of the columns j of tile column J, by tiles of rows."
function _svd_fg_tile!(Fm, Gm, Tt, R, S, σ, q, σf, δ, τ, J, b, w, mx::Bool=false, f::F=Float64) where {F}
    js = (J - 1) * b + 1:min(J * b, length(σ)); m = 0.0
    for I in 1:J, j in js
        is = (I - 1) * b + 1:min(I * b, j - 1)
        _svd_fg_col!(Fm, Gm, Tt, R, S, σ, q, σf, δ, τ, j, is, I == J, w)
        mx && (m = max(m, _fg_max(Fm, Gm, j, is, I == J, f)))
    end
    m
end

"max |f(x)| of F and G at (i, j), (j, i) for i in is, and at (j, j) if diag (while the tile is in the cache)."
function _fg_max(Fm, Gm, j, is, diag::Bool, f::F) where {F}
    m = diag ? max(abs(f(Fm[j, j])), abs(f(Gm[j, j]))) : 0.0
    @inbounds for i in is
        m = max(m, abs(f(Fm[i, j])), abs(f(Gm[i, j])), abs(f(Fm[j, i])), abs(f(Gm[j, i])))
    end
    m
end

_fg_work(::Type) = nothing
_fg_work(::Type{BigFloat}) = (BigFloat(), BigFloat(), BigFloat(), BigFloat(), BigFloat(), BigFloat())

# The pairs (i, j) for i in is (⊂ 1:j−1), and the diagonal entry j if diag.
function _svd_fg_col!(Fm, Gm, Tt, R, S, σ, q, σf, δ, τ, j, is, diag::Bool, ::Nothing)
    σj = σ[j]; qj = q[j]
    diag && (Fm[j, j] = R[j, j] / 2; Gm[j, j] = S[j, j] / 2)
    @inbounds for i in is
        if (abs(σf[j] - σf[i]) > δ || τ < Inf && abs(Float64(σ[j] - σ[i])) > τ) && abs(σf[j] + σf[i]) > δ   # τ: 22:05
            σi = σ[i]; qi = q[i]; Tij = Tt[i, j]; Tji = conj(Tt[j, i])
            r = inv(qj - qi); p = σi * σj
            a = σj * Tij + σi * Tji
            c = σj * Tji + σi * Tij
            Fm[i, j] = (a + qj * R[i, j] + p * S[i, j]) * r
            Gm[i, j] = (c + qj * S[i, j] + p * R[i, j]) * r
            Fm[j, i] = -((conj(a) + qi * R[j, i] + p * S[j, i]) * r)
            Gm[j, i] = -((conj(c) + qi * S[j, i] + p * R[j, i]) * r)
        else
            Fm[i, j] = R[i, j] / 2; Gm[i, j] = S[i, j] / 2
            Fm[j, i] = R[j, i] / 2; Gm[j, i] = S[j, i] / 2
        end
    end
end

"""
Complex elements: the columns of V turned by phases that make the diagonal of T = UᴴAV real and positive, in T, S = I − VᴴV and AV too. (As a small
correction in F and G this failed for values near zero, whose phase is noise: a large step is no rotation.)
"""
_svd_phases!(Tt, S, AV, V) = nothing
function _svd_phases!(Tt::AbstractMatrix{C}, S, AV, V) where {C<:Complex}
    u = _eps_of(Tt); turn = falses(size(V, 2)); ps = fill(one(C), size(V, 2))
    for j in axes(V, 2)
        z = Tt[j, j]; w = _f64(z); m = max(abs(real(w)), abs(imag(w)))
        (abs(imag(w)) <= u * real(w) || m == 0 || !isfinite(m)) && continue
        z *= ldexp(1.0, -clamp(exponent(m), -1000, 1000)); ps[j] = conj(z) / sqrt(abs2(z)); turn[j] = true
    end
    any(turn) || return nothing
    @_threads for j in axes(V, 2)
        p = ps[j]
        if turn[j]
            for X in (Tt, AV, V), i in axes(X, 1); X[i, j] *= p; end
        end
        for i in axes(S, 1); (turn[i] || turn[j]) && i != j && (S[i, j] *= conj(ps[i]) * p); end
    end
    nothing
end

const _RM = Base.MPFR.MPFRRoundingMode
for (f, c) in ((:_mpfr_mul!, :mpfr_mul), (:_mpfr_add!, :mpfr_add), (:_mpfr_sub!, :mpfr_sub), (:_mpfr_div!, :mpfr_div))
    @eval @inline $f(z::BigFloat, x::BigFloat, y::BigFloat) = (ccall(($(QuoteNode(c)), Base.MPFR.libmpfr), Int32,
        (Ref{BigFloat}, Ref{BigFloat}, Ref{BigFloat}, _RM), z, x, y, Base.MPFR.rounding_raw(BigFloat)); z)
end
@inline _mpfr_inv!(z::BigFloat, x::BigFloat) = (ccall((:mpfr_si_div, Base.MPFR.libmpfr), Int32,
    (Ref{BigFloat}, Clong, Ref{BigFloat}, _RM), z, 1, x, Base.MPFR.rounding_raw(BigFloat)); z)
@inline _mpfr_neg!(z::BigFloat, x::BigFloat) = (ccall((:mpfr_neg, Base.MPFR.libmpfr), Int32,
    (Ref{BigFloat}, Ref{BigFloat}, _RM), z, x, Base.MPFR.rounding_raw(BigFloat)); z)
@inline _mpfr_div_si!(z::BigFloat, x::BigFloat, c::Int) = (ccall((:mpfr_div_si, Base.MPFR.libmpfr), Int32,
    (Ref{BigFloat}, Ref{BigFloat}, Clong, _RM), z, x, c, Base.MPFR.rounding_raw(BigFloat)); z)        # as x / c
@inline _mpfr_si_sub!(z::BigFloat, c::Int, x::BigFloat) = (ccall((:mpfr_si_sub, Base.MPFR.libmpfr), Int32,
    (Ref{BigFloat}, Clong, Ref{BigFloat}, _RM), z, c, x, Base.MPFR.rounding_raw(BigFloat)); z)        # as c − x
@inline _mpfr_zero!(z::BigFloat) = (ccall((:mpfr_set_zero, Base.MPFR.libmpfr), Cvoid, (Ref{BigFloat}, Cint), z, 1); z)


# z ← (a + qv Rv + p Sv) r, negated if neg; x, y temporaries. z is the existing element of svd_refine's work array
# (20:28; a new BigFloat before, at the same precision).
@inline function _fg_entry!(z, a, qv, Rv, p, Sv, r, x, y, neg::Bool)
    _mpfr_mul!(x, qv, Rv); _mpfr_add!(y, a, x); _mpfr_mul!(x, p, Sv); _mpfr_add!(y, y, x)
    _mpfr_mul!(z, y, r)
    neg ? _mpfr_neg!(z, z) : z
end

function _svd_fg_col!(Fm, Gm, Tt, R, S, σ, q, σf, δ, τ, j, is, diag::Bool, w::NTuple{6,BigFloat})
    r, p, a, c, x, y = w
    σj = σ[j]; qj = q[j]
    diag && (_mpfr_div_si!(Fm[j, j], R[j, j], 2); _mpfr_div_si!(Gm[j, j], S[j, j], 2))
    @inbounds for i in is
        if (abs(σf[j] - σf[i]) > δ || τ < Inf && abs(Float64(σ[j] - σ[i])) > τ) && abs(σf[j] + σf[i]) > δ   # τ: 22:05
            σi = σ[i]; qi = q[i]; Tij = Tt[i, j]; Tji = Tt[j, i]
            _mpfr_sub!(x, qj, qi); _mpfr_inv!(r, x); _mpfr_mul!(p, σi, σj)
            _mpfr_mul!(a, σj, Tij); _mpfr_mul!(x, σi, Tji); _mpfr_add!(a, a, x)
            _mpfr_mul!(c, σj, Tji); _mpfr_mul!(x, σi, Tij); _mpfr_add!(c, c, x)
            _fg_entry!(Fm[i, j], a, qj, R[i, j], p, S[i, j], r, x, y, false)
            _fg_entry!(Gm[i, j], c, qj, S[i, j], p, R[i, j], r, x, y, false)
            _fg_entry!(Fm[j, i], a, qi, R[j, i], p, S[j, i], r, x, y, true)
            _fg_entry!(Gm[j, i], c, qi, S[j, i], p, R[j, i], r, x, y, true)
        else
            _mpfr_div_si!(Fm[i, j], R[i, j], 2); _mpfr_div_si!(Gm[i, j], S[i, j], 2)
            _mpfr_div_si!(Fm[j, i], R[j, i], 2); _mpfr_div_si!(Gm[j, i], S[j, i], 2)
        end
    end
end

mutable struct _SvdWork
    Ut::Matrix{BigFloat}; Vt::Matrix{BigFloat}     # Uᵀ, Vᵀ (their elements)
    R::Matrix{BigFloat}; S::Matrix{BigFloat}; AV::Matrix{BigFloat}; Tt::Matrix{BigFloat}
    Gm::Matrix{BigFloat}     # written in place by `_svd_fg_col!`; F goes into AV (not read after T = Uᵀ(AV), 21:02)
    Un::Matrix{BigFloat}; Vn::Matrix{BigFloat}     # the next U, V (swapped after each update)
    s::Vector{Float64}       # column sums of `_I_minus_frob!`
end

_svd_work(prec, n) = _SvdWork(Matrix{BigFloat}(undef, n, n), Matrix{BigFloat}(undef, n, n),
    (_bf_mat(prec, n, n) for _ in 1:7)..., zeros(n))

"R = I − UᵀU, S = I − VᵀV, T = Uᵀ A V of `svd_refine` into w, and ‖R‖ + ‖S‖ (nothing if `_nearest` is off)."
function _svd_RST!(w::_SvdWork, A, U, V)
    permutedims!(w.Ut, U, (2, 1)); permutedims!(w.Vt, V, (2, 1))
    nR = if _nearest(U)
        _I_minus_frob!(_mul_into!(w.R, w.Ut, U), w.s) + _I_minus_frob!(_mul_into!(w.S, w.Vt, V), w.s)
    else
        _I_minus!(_mul_into!(w.R, w.Ut, U)); _I_minus!(_mul_into!(w.S, w.Vt, V)); nothing
    end
    _mul_into!(w.AV, A, V)
    _mul_into!(w.Tt, w.Ut, w.AV)
    w.R, w.S, w.Tt, nR
end

"σᵢ = uᵢᵀ A vᵢ / ((uᵢᵀuᵢ + vᵢᵀvᵢ) / 2), the last step of `svd_refine` (AV = A V)."
function _svd_final!(σ, U, V, AV, m, n)
    @_threads for i in 1:n
        t = zero(σ[1]); uu = zero(t); vv = zero(t)
        for k in 1:m; t += _re(conj(U[k, i]) * AV[k, i]); uu += _re(conj(U[k, i]) * U[k, i]); end
        for k in 1:n; vv += _re(conj(V[k, i]) * V[k, i]); end
        σ[i] = t / ((uu + vv) / 2)
    end
    σ
end

# BigFloat: the sums in place (the same operations).
function _svd_final!(σ::Vector{BigFloat}, U, V, AV, m, n)
    prec = precision(BigFloat)
    @_threads for i in 1:n
        t = BigFloat(0; precision=prec); uu = BigFloat(0; precision=prec); vv = BigFloat(0; precision=prec)
        x = BigFloat(; precision=prec)
        @inbounds for k in 1:m
            _mpfr_mul!(x, U[k, i], AV[k, i]); _mpfr_add!(t, t, x); _mpfr_mul!(x, U[k, i], U[k, i]); _mpfr_add!(uu, uu, x)
        end
        @inbounds for k in 1:n; _mpfr_mul!(x, V[k, i], V[k, i]); _mpfr_add!(vv, vv, x); end
        σ[i] = t / ((uu + vv) / 2)
    end
    σ
end


"""
    svd_refine(A; maxit=30, verbose=false) -> (U, σ, V, info)

A = U Σ Vᵀ (U is m×n for m ≥ n, σ descending) in the precision of the element type, refined from Float64 LAPACK with
matrix-product iterations that square the error. For m > n, the QR factorization (`qr_ozaki!`) reduces it to the SVD of R.
BigFloat: the results have the precision of A's elements, whatever `precision(BigFloat)` is (since 2026-12-12).
"""
function svd_refine(A::AbstractMatrix{T}; maxit::Int=30, verbose::Bool=false, depth::Int=0) where {T}
    T === BigFloat && _prec(A) != precision(BigFloat) && return _at_prec(() -> svd_refine(A; maxit, verbose, depth), A)
    m, n = size(A); ea = _scale_exponent(A)
    if ea != 0
        U1, σ1, V1, info1 = svd_refine(_times_pow2(A, -ea); maxit, verbose, depth)
        return U1, _times_pow2(σ1, ea), V1, info1
    end
    if m < n
        V2, σ2, U2, info2 = svd_refine(_ct(A); maxit, verbose, depth)
        return U2, σ2, V2, info2
    end
    if m > n
        F = fresh(A); Tm = _late(qr_ozaki!, F)::Matrix{T}
        UR, σ2, V2, info2 = svd_refine(_triu_copy(view(F, 1:n, 1:n)); maxit, verbose, depth)
        Uf = _zeros_like(A, m, n)
        for j in 1:n, i in 1:n; Uf[i, j] = UR[i, j]; end
        Uf = fresh(Uf)
        _late(qr_mulQ!, Uf, F, Tm)
        return Uf, σ2, V2, info2
    end
    # (Names assigned once where a threaded closure captures them: σ assigned in the branches above and U, V reassigned
    # below made them `Core.Box`es of type Any, so the F, G loop dispatched per element: 1.1–2.75 times slower at 1
    # thread, design/t1_svd.md, 2026-12-12 18:28.)
    prec = _prec_of(A); u = _eps_of(A)
    nA = _frob(A); τ = _SVD_FULLGAP[] ? sqrt(n * u) * nA : Inf     # full-precision gaps above τ (`_svd_fg!`)
    F = svd(_tofloat64(A))
    U = _convert_like(T, F.U, prec); V = _convert_like(T, F.V, prec)
    σ = [zero(_re(A[1, 1])) for _ in 1:n]; iters = 0; ncl = 0; corr = Inf; prev = Inf
    w = T === BigFloat ? _svd_work(prec, n) : nothing      # BigFloat work arrays (as in eigen_refine, 20:28)
    fold = _SVD_FOLD[]; small = _SVD_SMALL[]; unscale = _SVD_UNSCALE[]; unscale_all = _SVD_UNSCALE_ALL[]
    for it in 1:maxit
        iters = it
        if w === nothing && fold
            Ut = _ct(U)
            R = mul_ozaki(Ut, U); S = mul_ozaki(_ct(V), V); nR = _I_minus_frob!(R) + _I_minus_frob!(S)
            AV = mul_ozaki(A, V); Tt = mul_ozaki(Ut, AV)
        elseif w === nothing
            R = _I_minus(_mT(U, U)); S = _I_minus(_mT(V, V)); nR = nothing
            AV = mul_ozaki(A, V); Tt = _mT(U, AV)
        else
            R, S, Tt, nR = _svd_RST!(w, A, U, V); AV = w.AV
        end
        _svd_phases!(Tt, S, AV, V)
        for i in 1:n; σ[i] = _re(Tt[i, i]) / (1 - _re(R[i, i] + S[i, i]) / 2); end
        # Wider margin than for eigenvalues: small singular values have absolute errors ~ u‖A‖ in σ̃, and pairs with
        # gaps just above that would get O(1) corrections.
        nR === nothing && (nR = _frob(R) + _frob(S))
        δ = 32 * (_offdiag_frob(Tt) + nA * nR)
        Fm = AV; Gm = w === nothing ? similar(Tt) : w.Gm   # F into AV, not read after T (BigFloat: written in place)
        mx = fold && w === nothing                       # BigFloat: the passes (the tile maximum was slower, 22:58)
        _, _, corr = _svd_fg!(Fm, Gm, Tt, R, S, σ, δ, τ, mx)
        mx || (corr = max(_maxabs(Fm), _maxabs(Gm)))
        if w === nothing
            Un = fresh(U); gemm_ozaki!(Un, U, Fm); U = Un
            Vn = fresh(V); gemm_ozaki!(Vn, V, Gm); V = Vn
        else
            Un = _bf_step!(w.Un, U, Fm); w.Un = U; U = Un
            Vn = _bf_step!(w.Vn, V, Gm); w.Vn = V; V = Vn
        end
        # Clusters: with the updated columns, eigendecompose (T_JJᵀ T_JJ − μ0² V_JᵀV_J)/scale (W); V_J ← V_J W, U_J ← A V_J Σ_J⁻¹.
        # The next iteration restores the orthogonality of U and V quadratically.
        cl = depth < 8 && δ > 64 * n * u * nA ? _clusters(σ, δ, τ) : Vector{Vector{Int}}()
        for J in cl
            smax = maximum(x -> abs(Float64(x)), σ[J])
            if minimum(x -> abs(Float64(x)), σ[J]) < 0.5 * smax || small && n * smax < nA
                # Cluster near zero: rescaled T_JJ = U_Jᵀ A V_J separates its singular values (squaring would lose digits). Recurse.
                # Small values (n σ < ‖A‖, `_SVD_SMALL`), equal or not: the rotations keep U orthogonal (A V_J / σ did not).
                TJ = _mT(U[:, J], mul_ozaki(A, V[:, J]))
                sc = _frob(TJ)
                sc <= 16 * u * nA && continue
                Us, σs, Vs, _ = svd_refine(TJ * real(T)(1 / sc); maxit, depth=depth + 1)
                _rotate_cols!(U, J, Us); _rotate_cols!(V, J, Vs)
                for (c, j) in enumerate(J); σ[j] = sc * σs[c]; end
                continue
            end
            VJ = V[:, J]; AVJ = mul_ozaki(A, VJ)
            G0 = _mT(AVJ, AVJ); BJ = _mT(VJ, VJ)
            μ0 = sum(σ[J]) / length(J)
            C = G0 - (μ0 * μ0) * BJ
            sc = _frob(C)
            if sc <= 16 * u * nA^2
                # Equal singular values: any V_J will do, but U_J must be A V_J / σ. Skipping the cluster (as for
                # eigenvalues) left U_Jᵀ A V_J with the Float64 start's off-diagonal ~1e−15 (Float64x2, 2026-12-12).
                iszero(μ0) && continue
                for (c, j) in enumerate(J)
                    σ[j] = μ0
                    for i in 1:m; U[i, j] = AVJ[i, c] / μ0; end
                end
                continue
            end
            isc = real(T)(1 / sc)
            μ, W, _ = eigen_refine(_sym(C * isc), _sym(BJ); maxit, depth=depth + 1)
            _rotate_cols!(V, J, W)
            UJ = mul_ozaki(AVJ, W)
            scu = unscale && (unscale_all || depth == 0 && sc * eps(Float64) > nR * Float64(μ0)^2) ? inv(isc) : sc  # `_SVD_UNSCALE`
            for (c, j) in enumerate(J)
                s_c = sqrt(max(μ0 * μ0 + μ[c] * scu, zero(μ0)))
                σ[j] = s_c
                iszero(s_c) && continue
                for i in 1:m; U[i, j] = UJ[i, c] / s_c; end
            end
        end
        ncl = max(ncl, length(cl))
        verbose && @printf("  iteration %d: max|F,G| = %.2e, ‖R‖ + ‖S‖ = %.2e, δ = %.2e, clusters %d\n", it, corr, nR, δ,
                           length(cl))
        (isempty(cl) && corr^2 * _gap_factor(σ, δ, nA, τ) <= 64 * n * u || corr <= 64 * n * u) && break   # as in eigen_refine
        # corr no longer falls: rounding noise divided by gaps that cannot be resolved better (as in eigen_refine). Four
        # equal singular values and three of 1e−12 (n = 100, from Float64 entries, so gaps of ~1e−16) kept corr at
        # ~2e−17 from the 3rd iteration to maxit = 30 with ‖R‖ + ‖S‖ at the rounding level, and `svd!` fell back to
        # GenericLinearAlgebra (Float64x2, x4, BigFloat; design/t1_svd.md 21:33). Stops only when this update leaves
        # UᵀU − I, VᵀV − I at about ‖F‖² + ‖G‖² ≤ nu (otherwise as before).
        _SVD_FIX[] && it >= 3 && corr > prev / 16 && isempty(cl) && nR <= 64 * n * u &&
            _frob(Fm)^2 + _frob(Gm)^2 <= n * u && break
        prev = corr
    end
    AV = w === nothing ? mul_ozaki(A, V) : _mul_into!(w.AV, A, V)    # final values from the final vectors
    _svd_final!(σ, U, V, AV, m, n)
    for i in 1:n                                         # absorb negative singular values into U, sort descending
        if σ[i] < 0
            σ[i] = -σ[i]; for k in 1:m; U[k, i] = -U[k, i]; end
        end
    end
    # Depth 0 only: in the c × c problems the order is free (the caller rotates the columns), and changing it there changed
    # the iterations and bits of the caller (Float64x2 cl6 of design/t1_svd.md 00:34).
    p = _SVD_SORTFULL[] && depth == 0 ? sortperm(σ; rev=true) : sortperm(Float64.(σ); rev=true)   # stable
    U[:, p], σ[p], V[:, p], (iters=iters, clusters=ncl, corr=corr)
end

# LinearAlgebra integration (2026-12-12): `eigen`/`eigvals` of a `Symmetric` or real `Hermitian` wrapping a dense strided
# matrix, and `svd`/`svdvals` of a dense strided matrix, of MultiFloat or BigFloat elements, use the refinements above
# instead of GenericLinearAlgebra's direct methods (which this package depends on, so they were the methods taken): at
# n = 300 (Apple M6, 8 threads) `eigen` 0.263 → 0.037 s for Float64x2, 2.85 → 0.106 s for Float64x4, 12.1 → 0.15 s for
# BigFloat 212, with residuals ‖A V − V Λ‖ / ‖A‖ about 100 times smaller. The results are
# LinearAlgebra's `Eigen` (values ascending, or by `sortby`) and `SVD` (values descending). Not refined, but
# GenericLinearAlgebra's methods (through `eigen_mt`, the same bits, threaded, for eigen): with `set_matmul!(:generic)`, with
# keywords other than `sortby`/`alg` (eigen) or with `full = true`, `atol`/`rtol` (svd), below `_LA_LU_MIN` rows or
# columns, and when a refinement does not settle within its iterations. The values alone (`eigvals`, `svdvals`) are
# refined from `_refine_vals_min` on (GenericLinearAlgebra's methods without vectors are faster below: n = 100 eigvals
# Float64x2 0.0018 against 0.0061 s, x4 0.022 / 0.019, BigFloat 0.054 / 0.027; svdvals x2 0.0057 / 0.0137).
# BigFloat (2026-12-12 15:58): these LinearAlgebra methods compute at the current `precision(BigFloat)`, as `lu`, `qr`
# and GenericLinearAlgebra: the elements are first rounded to it (`_ldiv_fresh!`, new objects in the method's own copy).
# Before, the refined path (n ≥ 16) kept the elements' precision and the direct path did not (review 2026-12-12, risk 1).
# The package's refinements (`eigen_refine`, `svd_refine`, …) compute at the elements' precision. Exceptions, at the
# current `precision(BigFloat)` as GenericLinearAlgebra: `eigen_mt`, `eigen_proj`, `xtHx_mt` and `inv_ozaki`.
const _RefineInfo = @NamedTuple{iters::Int, clusters::Int, corr::Float64}
const _HPSymEig{T} = Union{Symmetric{T,<:StridedMatrix{T}},Hermitian{T,<:StridedMatrix{T}}}
_refine_vals_min(::Type{T}) where {T} = T <: MultiFloat{Float64,2} ? 300 : T === BigFloat ? 50 : 100
_refine_vals_min(::Type{<:WideFloat}) = 3                        # the generic methods need very many steps for them (n = 30 svdvals: 223 ms against 11)
_refine_from(::Type{T}) where {T} = T <: WideFloat ? 3 : _LA_LU_MIN
# The generic methods square the elements, which MultiFloat has no room for if they are very large or small.
function _generic_svd!(A; atol=0, rtol=0, kws...)
    ea = iszero(atol) ? _scale_exponent(A) : 0; F = _generic(LinearAlgebra.svd!, Tuple{StridedMatrix}, ea == 0 ? A : _times_pow2(A, -ea); atol, rtol, kws...)
    ea == 0 ? F : LinearAlgebra.SVD(F.U, _times_pow2(F.S, ea), F.Vt)
end
function _generic_svdvals!(A; kws...)
    ea = isempty(kws) ? _scale_exponent(A) : 0; σ = _generic(LinearAlgebra.svdvals!, Tuple{StridedMatrix}, ea == 0 ? A : _times_pow2(A, -ea); kws...)
    ea == 0 ? σ : _times_pow2(σ, ea)
end
function _generic_eigvals!(A; sortby, kws...)
    LinearAlgebra.LAPACK.chkfinite(A)                         # the generic iteration would not end
    ea = isempty(kws) ? _scale_exponent(A) : 0; λ = _generic(LinearAlgebra.eigvals!, Tuple{StridedMatrix}, ea == 0 ? A : _times_pow2(A, -ea); sortby, kws...)
    ea == 0 && return λ
    λ = _times_pow2(λ, ea); sortby === nothing ? λ : sort!(λ; by=sortby)
end
"From this size on the values of a general matrix come from `eigen`, if it converges (it does not for defective ones)."
_refine_general_min(::Type{T}) where {T} = T <: MultiFloat{Float64,2} ? 300 : T <: WideFloat ? 3 : 24

function LinearAlgebra.eigen!(A::_HPSymEig{T}; sortby::Union{Function,Nothing}=nothing, alg=nothing, kws...) where {T<:_HPAnyReal}
    λ, X = _eigen_la(A, sortby, kws)
    LinearAlgebra.Eigen(λ, X)
end

function LinearAlgebra.eigvals!(A::_HPSymEig{T}; sortby::Union{Function,Nothing}=nothing, alg=nothing,
                                kws...) where {T<:_HPAnyReal}
    if _MATMUL[] === :generic || size(A, 1) < _refine_vals_min(T) || !isempty(kws)
        S = Symmetric(parent(A), A.uplo == 'U' ? :U : :L)
        ea = isempty(kws) ? _scale_exponent(S) : 0; ea == 0 || (S = Symmetric(_times_pow2(Matrix(S), -ea)))
        λ = _generic(LinearAlgebra.eigvals!, Tuple{Symmetric{R,M} where {R<:Real,M<:AbstractMatrix{<:R}}}, S; kws...,
                     (sortby === nothing ? (;) : (; sortby))...)::Vector{T}
        ea == 0 && return λ
        λ = _times_pow2(λ, ea); return sortby === nothing ? λ : sort!(λ; by=sortby)
    end
    first(_eigen_la(A, sortby, kws))
end

# `eigmin`, `eigmax`, `eigvals(A, irange)` and `eigvals(A, vl, vu)` (LinearAlgebra calls these methods; neither this
# package nor GenericLinearAlgebra had them, review 2026-12-12 #13): all the values, ascending, then the selection;
# the interval is (vl, vu] as LAPACK's syevr.
LinearAlgebra.eigvals!(A::_HPSymEig{T}, irange::UnitRange) where {T<:_HPAnyReal} = sort!(eigvals!(A))[irange]

LinearAlgebra.eigvals!(A::_HPSymEig{T}, vl::Real, vu::Real) where {T<:_HPAnyReal} = filter!(x -> vl < x <= vu, sort!(eigvals!(A)))

# The stored triangle of P at precision(BigFloat), new objects (the other triangle may be undefined: LinearAlgebra's
# copy of a `Symmetric` fills only the stored one). `_fresh_tri!` (ldiv.jl).
_round_tri!(P::AbstractMatrix{BigFloat}, uplo::Char) = (_fresh_tri!(P, uplo != 'U'); P)

function _eigen_la(A::_HPSymEig{T}, sortby, kws) where {T}
    T === BigFloat && _round_tri!(parent(A), A.uplo)             # the current precision (comment above)
    n = size(A, 1); S = Symmetric(parent(A), A.uplo == 'U' ? :U : :L)
    direct() = (F = _late(eigen_mt, S; kws..., (sortby === nothing ? (;) : (; sortby))...); (F.values::Vector{T}, F.vectors::Matrix{T}))
    (_MATMUL[] === :generic || n < _refine_from(T) || !isempty(kws)) && return direct()
    λ, X, info = _late(eigen_refine, Matrix(S))::Tuple{Vector{T},Matrix{T},_RefineInfo}
    info.iters < 30 || info.corr <= 64 * n * _eps_of(X) || return direct()
    p = sortby === nothing ? sortperm(λ) : sortperm(λ; by=sortby)
    λ[p], X[:, p]
end

# The generalized symmetric-definite problem A x = λ B x (A symmetric, B symmetric positive definite), 2026-12-12: a
# MethodError before (neither LinearAlgebra nor GenericLinearAlgebra has a generic method). `eigen_refine(A, B)` from
# LAPACK's `sygvd` on the Float64 rounding; the vectors are B-orthonormal (Vᵀ B V = I), as LAPACK's. There is no
# generic method to fall back to, so a refinement that does not converge is an ArgumentError.
function LinearAlgebra.eigen!(A::_HPSymEig{T}, B::_HPSymEig{T}; sortby::Union{Function,Nothing}=nothing) where {T<:_HPAnyReal}
    λ, X = _eigen_gen_la(Matrix(Symmetric(parent(A), A.uplo == 'U' ? :U : :L)),
                         Matrix(Symmetric(parent(B), B.uplo == 'U' ? :U : :L)), sortby)
    LinearAlgebra.GeneralizedEigen(λ, X)
end
LinearAlgebra.eigvals!(A::_HPSymEig{T}, B::_HPSymEig{T}; sortby::Union{Function,Nothing}=nothing) where {T<:_HPAnyReal} =
    LinearAlgebra.eigen!(A, B; sortby).values
function LinearAlgebra.eigen!(A::StridedMatrix{T}, B::StridedMatrix{T};
                              sortby::Union{Function,Nothing}=LinearAlgebra.eigsortby) where {T<:_HPAnyReal}
    LinearAlgebra.issymmetric(A) && LinearAlgebra.issymmetric(B) || throw(ArgumentError(
        "eigen(A, B): only symmetric A with symmetric positive definite B is supported for $T"))
    LinearAlgebra.GeneralizedEigen(_eigen_gen_la(Matrix(A), Matrix(B), sortby)...)
end
LinearAlgebra.eigvals!(A::StridedMatrix{T}, B::StridedMatrix{T};
                       sortby::Union{Function,Nothing}=LinearAlgebra.eigsortby) where {T<:_HPAnyReal} =
    LinearAlgebra.eigen!(A, B; sortby).values
function _eigen_gen_la(A::Matrix{T}, B::Matrix{T}, sortby) where {T}
    n = LinearAlgebra.checksquare(A)
    LinearAlgebra.checksquare(B) == n || throw(DimensionMismatch("A is $n×$n, B is $(size(B, 1))×$(size(B, 2))"))
    T === BigFloat && (_ldiv_fresh!(A); _ldiv_fresh!(B))         # new arrays here: the current precision
    n == 0 && return (T[], zeros(T, 0, 0))
    λ, X, info = _late(eigen_refine, A, B)::Tuple{Vector{T},Matrix{T},_RefineInfo}
    info.iters < 30 || info.corr <= 64 * n * _eps_of(X) || throw(ArgumentError(
        "eigen(A, B): the refinement from Float64 did not converge (last correction $(info.corr))"))
    p = sortby === nothing ? sortperm(λ) : sortperm(λ; by=sortby)
    λ[p], X[:, p]
end

function LinearAlgebra.svd!(A::StridedMatrix{T}; full::Bool=false, alg=nothing, atol::Real=0, rtol::Real=0,
                            kws...) where {T<:_HPAnyReal}
    T === BigFloat && _ldiv_fresh!(A)                            # the current precision (comment above)
    m, n = size(A)
    direct() = _generic_svd!(A; full, atol, rtol, kws...)::LinearAlgebra.SVD{T,T,Matrix{T},Vector{T}}
    if _MATMUL[] === :generic || min(m, n) < _refine_from(T) || full || !iszero(atol) || !iszero(rtol) || !isempty(kws)
        return direct()
    end
    U, σ, V, info = _late(svd_refine, A)::Tuple{Matrix{T},Vector{T},Matrix{T},_RefineInfo}
    if !(info.iters < 30 || info.corr <= 64 * max(m, n) * _eps_of(U))
        return direct()
    end
    p = sortperm(σ; rev=true)
    LinearAlgebra.SVD(U[:, p], σ[p], permutedims(V[:, p]))
end

function LinearAlgebra.svdvals!(A::StridedMatrix{T}; kws...) where {T<:_HPAnyReal}
    (_MATMUL[] === :generic || min(size(A)...) < _refine_vals_min(T) || !isempty(kws)) &&
        return _generic_svdvals!(A; kws...)::Vector{T}
    svd!(A).S
end

# `eigen` of a general (nonsymmetric) real matrix, 2026-12-12. GenericLinearAlgebra, which this package depends on, has
# `eigvals` and a `schur` for these element types but no `eigen` (a MethodError before), and its Schur form keeps no Z.
# Here: LAPACK's `geev` on the Float64 rounding gives X (real, a complex pair as the columns Re v, Im v) with
# A X = X D, D block diagonal (1×1 for a real eigenvalue, 2×2 for a pair). Each iteration forms W = X⁻¹ (A X) (the
# package's LU and products) and the correction X ← X (I + E) with Dᵢ Eᵢⱼ − Eᵢⱼ Dⱼ = −Wᵢⱼ for the blocks i ≠ j
# (Dᵢ = Wᵢᵢ), which squares the error of simple eigenvalues. Eigenvalues that Float64 cannot separate (multiple or
# clustered) make these small systems nearly singular: then an ArgumentError (there is no generic method to fall back to).
function _eigen_general(A::Matrix{T}; maxit::Int=12, depth::Int=0) where {T}
    T === BigFloat && _prec(A) != precision(BigFloat) && return _at_prec(() -> _eigen_general(A; maxit, depth), A)
    ea = _scale_exponent(A); ea == 0 || return ((λ1, X1) = _eigen_general(_times_pow2(A, -ea); maxit, depth); (_times_pow2(λ1, ea), X1))
    n = size(A, 1); u = _eps_of(A); prec = _prec_of(A)
    A64 = Float64.(A); nA = max(opnorm(A64, 1), floatmin(Float64))
    wr, wi, _, V64 = LinearAlgebra.LAPACK.geev!('N', 'V', A64)            # (WR, WI, VL, VR)
    # Real eigenvalues closer than 1e−10‖A‖ in Float64 (multiple ones, 2026-12-12) form one block: the corrections
    # between blocks divide by the differences of the values, so the iteration refines only the invariant subspace of
    # the cluster, and the block is solved afterwards (equal values, or a recursion on the shifted and scaled block).
    blocks, ispair, perm = _general_blocks(wr, wi, 1e-10 * nA)
    X = _convert_like(T, V64[:, perm], prec)
    corr = Inf; prev = Inf; W = similar(X)
    # A defective cluster (a Jordan block) gives Float64 eigenvectors that are parallel: X is singular. Then stop and
    # report it as not converged (an ArgumentError below), as before the clusters were merged.
    solveW(X) = try X \ (A * X) catch e; e isa LinearAlgebra.SingularException ? nothing : rethrow() end
    for it in 1:maxit
        Wn = solveW(X); Wn === nothing && (corr = Inf; break); W = Wn
        E = _block_corrections(W, blocks)
        corr = maximum(x -> abs(Float64(x)), E; init=0.0)
        isfinite(corr) || break
        X = X + X * E
        for (k, b) in enumerate(blocks)                     # unit columns (a pair: unit 2-norm of the block)
            for c in (ispair[k] ? (b,) : b)
                s = sqrt(sum(abs2, view(X, :, c)) / length(c))
                view(X, :, c) ./= s
            end
        end
        if corr^2 <= 64 * n * u
            Wn = solveW(X); Wn === nothing ? (corr = Inf) : (W = Wn)
            break
        end
        it >= 3 && corr > prev / 4 && break
        prev = corr
    end
    (isfinite(corr) && corr^2 <= 64 * n * u) || throw(ArgumentError(
        "eigen: the refinement from Float64 did not converge (last correction $(corr)): eigenvalues that Float64 " *
        "cannot separate (multiple complex pairs, or defective ones) are not supported for nonsymmetric matrices"))
    λr = Vector{T}(undef, n)
    for (k, b) in enumerate(blocks)
        ispair[k] && continue
        if length(b) == 1
            λr[b[1]] = W[b[1], b[1]]
            continue
        end
        Wb = W[b, b]; m = length(b); μ = sum(Wb[i, i] for i in 1:m) / m
        D = Wb - μ * Matrix{T}(I, m, m); s = maximum(x -> abs(Float64(x)), D)
        # Equal values: any basis of the eigenspace. Below 64 m u‖A‖ surely; up to 1e4 m u‖A‖ (rounding times the
        # condition of X) when the scaled block has no real eigendecomposition, i.e. it is noise (seen with BigFloat,
        # a triple value, 2026-12-12).
        if s <= 64 * m * u * nA
            λr[b] .= μ
        else
            depth < 4 || throw(ArgumentError("eigen: clustered eigenvalues could not be separated"))
            sT = _convert_like(T, fill(s, 1, 1), prec)[1, 1]        # the same scale both ways (not T(1/s))
            sub = try
                _eigen_general(D ./ sT; maxit, depth=depth + 1)
            catch e
                e isa ArgumentError || rethrow(); nothing
            end
            if sub !== nothing && !(eltype(sub[1]) <: Complex)
                λr[b] .= μ .+ sT .* sub[1]
                X[:, b] = X[:, b] * sub[2]
            elseif s <= 1e4 * m * u * nA
                λr[b] .= μ
            else
                throw(ArgumentError("eigen: clustered eigenvalues with complex values (e.g. multiple complex pairs) " *
                                    "or defective ones are not supported"))
            end
        end
    end
    if !any(ispair)                                          # all real
        V = X
        for j in 1:n; view(V, :, j) ./= sqrt(sum(abs2, view(V, :, j))); end
        return λr, V
    end
    C = Complex{T}
    λ = Vector{C}(undef, n); V = Matrix{C}(undef, n, n)
    for (k, b) in enumerate(blocks)
        if !ispair[k]
            for j in b
                λ[j] = C(λr[j], zero(λr[j]))
                s = sqrt(sum(abs2, view(X, :, j)))
                for i in 1:n; V[i, j] = C(X[i, j] / s, zero(s)); end
            end
        else
            j = b[1]; a, bb, c, d = W[j, j], W[j, j+1], W[j+1, j], W[j+1, j+1]
            μr = (a + d) / 2; disc = (a - d)^2 / 4 + bb * c         # < 0 for a pair
            μi = sqrt(-disc)
            μ = C(μr, μi)
            y = abs(bb) >= abs(c) ? C[C(bb, zero(bb)), μ - a] : C[μ - d, C(c, zero(c))]   # (D − μ I) y = 0
            v = [C(X[i, j], zero(a)) * y[1] + C(X[i, j+1], zero(a)) * y[2] for i in 1:n]
            k = argmax(abs.(v)); v .*= abs(v[k]) / v[k]; v ./= sqrt(sum(abs2, v))   # largest component real, unit norm
            λ[j] = μ; λ[j+1] = conj(μ)
            V[:, j] = v; V[:, j+1] = conj.(v)
        end
    end
    λ, V
end

"""
Blocks of `_eigen_general` from the Float64 eigenvalues: each real value is a node, each complex pair is a node at
wr + i|wi|; nodes closer than δ (single linkage) form one block, solved after the iteration. A node alone keeps its
1×1 or 2×2 block (a pair: `ispair`). Returns the blocks as ranges of the reordered columns, `ispair` and the order.
"""
function _general_blocks(wr::Vector{Float64}, wi::Vector{Float64}, δ::Float64)
    n = length(wr); cols = Vector{Vector{Int}}(); z = ComplexF64[]; j = 1
    while j <= n
        if wi[j] != 0; push!(cols, [j, j + 1]); push!(z, complex(wr[j], abs(wi[j]))); j += 2
        else push!(cols, [j]); push!(z, complex(wr[j], 0.0)); j += 1 end
    end
    N = length(z); root = collect(1:N)
    find(a) = (while root[a] != a; root[a] = root[root[a]]; a = root[a]; end; a)
    o = sortperm(real.(z))
    for a in 1:N
        for b in a+1:N                                       # (a separate loop: `break` leaves only this one)
            real(z[o[b]]) - real(z[o[a]]) > δ && break
            abs(z[o[b]] - z[o[a]]) <= δ && (root[find(o[b])] = find(o[a]))
        end
    end
    groups = Dict{Int,Vector{Int}}()
    for a in o; push!(get!(groups, find(a), Int[]), a); end
    perm = Int[]; blocks = UnitRange{Int}[]; ispair = Bool[]
    for a in o
        find(a) == a || continue
        g = groups[a]; c = reduce(vcat, cols[g])
        push!(blocks, length(perm)+1:length(perm)+length(c)); push!(ispair, length(g) == 1 && length(c) == 2); append!(perm, c)
    end
    blocks, ispair, perm
end

"The correction E of `_eigen_general`: Eᵢⱼ from `_block_sylv` for the blocks i ≠ j, zero diagonal blocks."
function _block_corrections(W::Matrix{T}, blocks::Vector{UnitRange{Int}}) where {T}
    n = size(W, 1); E = _zeros_like(W, n, n)
    @_threads for jb in eachindex(blocks)
        bj = blocks[jb]
        for bi in blocks
            bi == bj && continue
            Eij = _block_sylv(W[bi, bi], W[bj, bj], W[bi, bj])
            for (c, jj) in enumerate(bj), (r, ii) in enumerate(bi)
                E[ii, jj] = Eij[r, c]
            end
        end
    end
    E
end

"Eᵢⱼ with Dᵢ E − E Dⱼ = −R for 1×1 or 2×2 blocks."
function _block_sylv(Di::AbstractMatrix{T}, Dj::AbstractMatrix{T}, R::AbstractMatrix{T}) where {T}
    p, q = size(R)
    if p == 1 && q == 1
        return fill(-R[1, 1] / (Di[1, 1] - Dj[1, 1]), 1, 1)
    end
    # vec(Dᵢ E − E Dⱼ) = (I_q ⊗ Dᵢ − Dⱼᵀ ⊗ I_p) vec(E)
    K = Matrix{T}(undef, p * q, p * q)
    for c1 in 1:q, r1 in 1:p, c2 in 1:q, r2 in 1:p
        K[(c1 - 1) * p + r1, (c2 - 1) * p + r2] = (c1 == c2 ? Di[r1, r2] : zero(T)) - (r1 == r2 ? Dj[c2, c1] : zero(T))
    end
    reshape(LinearAlgebra.generic_lufact!(K, LinearAlgebra.RowMaximum(); check=false) \ (-vec(R)), p, q)
end

function LinearAlgebra.eigen!(A::StridedMatrix{T}; permute::Bool=true, scale::Bool=true,
                              sortby::Union{Function,Nothing}=LinearAlgebra.eigsortby) where {T<:_HPAnyReal}
    n = LinearAlgebra.checksquare(A)
    n == 0 && return LinearAlgebra.Eigen(T[], zeros(T, 0, 0))
    LinearAlgebra.issymmetric(A) && return LinearAlgebra.eigen!(Symmetric(A); sortby)
    T === BigFloat && _ldiv_fresh!(A)
    λ, V = _late(_eigen_general, Matrix(A))::Union{Tuple{Vector{T},Matrix{T}},Tuple{Vector{Complex{T}},Matrix{Complex{T}}}}
    if sortby !== nothing
        p = sortperm(λ; by=sortby); λ = λ[p]; V = V[:, p]
    end
    LinearAlgebra.Eigen(λ, V)
end
function LinearAlgebra.eigvals!(A::StridedMatrix{T}; sortby::Union{Function,Nothing}=LinearAlgebra.eigsortby, kws...) where {T<:_HPAnyReal}
    n = LinearAlgebra.checksquare(A); generic(B) = _generic_eigvals!(B; sortby, kws...)::Union{Vector{T},Vector{Complex{T}}}
    _MATMUL[] === :generic || n < _refine_general_min(T) || !isempty(kws) || LinearAlgebra.issymmetric(A) ? generic(A) :
        @something(_eigvals_refined(A, sortby), generic(A))
end
"The values from `eigen`; nothing if its refinement does not converge."
_eigvals_refined(A, sortby) = try eigen!(copy(A); sortby).values catch e; e isa Union{ArgumentError,LinearAlgebra.LAPACKException} || rethrow(); nothing end
