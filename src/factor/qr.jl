# Householder QR. Panels of width nb are factored recursively (Elmroth–Gustavson, the form of LAPACK geqrt3) and the
# block reflector I − V T Vᵀ is applied to the remaining columns with matrix products (Ozaki scheme).

# V, Vᵀ and transposes as lazy views (no copies): the products read their entries through `getindex`, so they need
# no explicit V (V of a panel and its transpose were most of what a QR call allocated: Float64x4 M = 2000, 2026-12-12).
"Column c of V as a vector over the rows: W[c, i] = V[i, c] (unit diagonal, zero above it; V below the diagonal of A)."
struct _QrVc{T,M<:AbstractMatrix{T}} <: AbstractMatrix{T}
    A::M; z::T; o::T
end
Base.size(W::_QrVc) = (size(W.A, 2), size(W.A, 1))
@inline Base.getindex(W::_QrVc, c::Int, i::Int) = @inbounds i > c ? W.A[i, c] : i == c ? W.o : W.z

"Row i of V: W[i, c] = V[i, c]."
struct _QrVr{T,M<:AbstractMatrix{T}} <: AbstractMatrix{T}
    A::M; z::T; o::T
end
Base.size(W::_QrVr) = size(W.A)
@inline Base.getindex(W::_QrVr, i::Int, c::Int) = @inbounds i > c ? W.A[i, c] : i == c ? W.o : W.z

"Columns of X as vectors: W[q, i] = X[i, q]."
struct _QrCols{T,M<:AbstractMatrix{T}} <: AbstractMatrix{T}
    X::M
    _QrCols(X::AbstractMatrix{T}) where {T} = new{T,typeof(X)}(X)   # (the default constructor is ambiguous with MultiFloats')
end
Base.size(W::_QrCols) = reverse(size(W.X))
@inline Base.getindex(W::_QrCols, q::Int, i::Int) = @inbounds W.X[i, q]

"(0, 1) in A's element type for `_QrVc` and `_QrVr` (BigFloat: at A's precision; read only)."
_zero_one(A::AbstractMatrix{T}) where {T} = (zero(T), one(T))
_zero_one(A::AbstractMatrix{BigFloat}) = (p = _prec(A); (BigFloat(0; precision=p), BigFloat(1; precision=p)))

"Whether `_gemm!` runs C ± A B (A M×K, N columns) on the CPU threads (`gemm_mt!`): its choice, repeated here."
function _gemm_on_cpu(A::AbstractMatrix{T}, N::Int) where {T}
    M, K = size(A)
    meth = if T <: _HPReal
        _MATMUL[] === :naive ? :naive : _MATMUL[] === :ozaki ? :ozaki :
            matmul_method(T, M, N, K; bits=T === BigFloat ? _prec(A) : nbits_of(T))
    elseif T <: MultiFloat && K >= 32 && M * N >= 1024
        :ozaki
    else
        :naive
    end
    meth !== :ozaki
end

"""
The A operand of a product C ± L B with N columns: the lazy view L itself, or a copy of L in the work vector `ws` (grown
as needed) when `_gemm!` runs the product on the CPU threads with isbits elements. The inner loop of `gemm_mt!` runs
over A's rows and was 25–50% slower through `_QrVc`/`_QrVr` (Float64x2/x4, panels of 8–16 columns); the Ozaki products
read A once for its residues and were 3–25% faster through the views than with V and Vᵀ made first. The copy is used
before the next call with the same `ws`.
"""
function _qr_opA(L::AbstractMatrix{T}, ws::Vector{T}, N::Int) where {T}
    isbitstype(T) && _gemm_on_cpu(L, N) || return L
    M, K = size(L)
    length(ws) < M * K && resize!(ws, M * K)
    D = reshape(view(ws, 1:M*K), M, K)
    @inbounds for k in 1:K, i in 1:M; D[i, k] = L[i, k]; end
    D
end

"Set X to zero in place (BigFloat: values set into X's own elements, which stay distinct objects)."
_fill_zero!(X::AbstractMatrix{T}) where {T} = (fill!(X, zero(T)); nothing)

function _fill_zero!(X::AbstractMatrix{BigFloat})
    isempty(X) && return nothing
    z = BigFloat(0; precision=_prec(X))
    @inbounds for x in X; mpfr_set!(x, z); end
    nothing
end

"Transpose of an upper triangular T (new matrix, zeros above the diagonal, elements shared)."
function _triu_t(T::AbstractMatrix{E}) where {E}
    n = size(T, 1); z = E === BigFloat ? BigFloat(0; precision=_prec(T)) : zero(E)
    [i >= j ? T[j, i] : z for i in 1:n, j in 1:n]
end

_triu_copy(T::AbstractMatrix{E}) where {E} = (n = size(T, 1); z = E === BigFloat ? BigFloat(0; precision=_prec(T)) : zero(E); [i <= j ? T[i, j] : z for i in 1:n, j in 1:n])

"The sum of squares s is neither zero nor NaN, and it and α² are far from the limits of the exponents (WideFloat has none to care about)."
_squares_ok(s, α) = 0x1p-900 < Float64(s) < 0x1p900 && abs(Float64(α)) < 0x1p450
_squares_ok(s::WideFloat, α) = isfinite(s) && !iszero(s)

"""
Householder reflector of x (LAPACK larfg): H x = β e₁ with H = I − τ v vᵀ, v₁ = 1. Overwrite x[1] with β and x[2:end] with v[2:end]; return τ.
"""
function _larfg!(x::AbstractVector{T}) where {T}
    n = length(x)
    n <= 1 && return zero(T)
    ss = _sumsq(x, 2:n); α = x[1]
    if _squares_ok(ss, α)
        β = -copysign(sqrt(α * α + ss), α)
    else      # zero, NaN, or squares that overflowed (|x| > 2^511) or vanished (< 2^−511): sum them again scaled by a
              # power of 2, 2^−e, so no rounding is added (2026-12-12 review: NaN, or τ = 0 and no reflection)
        c = zero(T); @inbounds for i in 2:n; c = max(c, abs(x[i])); end
        iszero(c) && return zero(T)
        d = max(abs(α), c)
        e = isfinite(d) ? exponent(Float64(d)) : 0
        sc = T(ldexp(1.0, -e)); ss = zero(T)
        @inbounds for i in 2:n; y = x[i] * sc; ss += y * y; end
        a = α * sc
        β = -copysign(sqrt(a * a + ss), α) * T(ldexp(1.0, e))
    end
    τ = (β - α) / β
    s = inv(α - β)
    _scale_range!(x, 2:n, s)
    x[1] = β
    τ
end

function _larfg!(x::AbstractVector{BigFloat})
    n = length(x); p = precision(x[1])
    n <= 1 && return BigFloat(0; precision=p)
    ss = _sumsq(x, 2:n)
    iszero(ss) && return BigFloat(0; precision=p)
    β, τ, s = _larfg_scalars(x[1], ss, p)
    _scale_range!(x, 2:n, s)
    mpfr_set!(x[1], β)
    τ
end

"""
β = −sign(α)·√(α² + ss), τ = (β − α)/β and s = 1/(α − β) at precision p, the precision of the elements (2026-12-12
review 4: these were at `precision(BigFloat)`). With p = `precision(BigFloat)` the same roundings as before.
"""
function _larfg_scalars(α::BigFloat, ss::BigFloat, p::Int)
    β = BigFloat(; precision=p); mpfr_mul!(β, α, α); mpfr_add!(β, β, ss); mpfr_sqrt!(β, β)
    signbit(α) || mpfr_neg!(β, β)
    τ = BigFloat(; precision=p); mpfr_sub!(τ, β, α); mpfr_div!(τ, τ, β)
    s = BigFloat(; precision=p); mpfr_sub!(s, α, β); mpfr_div!(s, BigFloat(1; precision=p), s)
    β, τ, s
end

function _sumsq(x::AbstractVector{T}, r) where {T}
    s = zero(T); @inbounds for i in r; s += x[i] * x[i]; end; s
end

function _sumsq(x::AbstractVector{BigFloat}, r)
    s = BigFloat(0; precision=precision(x[1])); @inbounds for i in r; mpfr_fma!(s, x[i], x[i], s); end; s
end

_scale_range!(x::AbstractVector, r, s) = (@inbounds for i in r; x[i] *= s; end; nothing)

_scale_range!(x::AbstractVector{BigFloat}, r, s::BigFloat) = (@inbounds for i in r; mpfr_mul!(x[i], x[i], s); end; nothing)

"""
Recursive QR of a panel A (m×n); write the upper triangular T (n×n, I − V T Vᵀ = H₁⋯Hₙ) into Tm (geqrt3).
A is overwritten by R (upper triangle) and V (below the diagonal; v₁ = 1 is implicit). The products read V from A
(`_QrVr`, `_QrVc`); ws is the work vector of `_qr_opA`, shared by all levels of the recursion and by the caller's
panels. MultiFloat and BigFloat panels of at most `leaf` columns are factored column by column (`_geqr2_team!`; 0: never, as in
`method=:left`).
"""
function _geqrt3!(A::AbstractMatrix{E}, Tm::AbstractMatrix{E}, ws::Vector{E}=E[]; leaf::Int=0) where {E}
    m, n = size(A)
    n <= _WIDE_QR_LEAF[] && _wide_qr(A) && return _geqr2_wide!(A, Tm)
    n <= leaf && m >= n && (E <: MultiFloat || E === BigFloat) && return _geqr2_team!(A, Tm)
    if n == 1
        τ = _larfg!(view(A, :, 1))
        _setel!(Tm, 1, 1, τ)
        return nothing
    end
    n1 = n ÷ 2
    A1 = view(A, :, 1:n1); A2 = view(A, :, n1+1:n)
    _geqrt3!(A1, view(Tm, 1:n1, 1:n1), ws; leaf)
    z, o = _zero_one(A)
    # A2 ← (I − V1 T1 V1ᵀ)ᵀ A2 = A2 − V1 T1ᵀ (V1ᵀ A2)
    W = _zeros_like(A, n1, n - n1)
    _gemm!(W, _qr_opA(_QrVc(A1, z, o), ws, n - n1), A2)
    W2 = _zeros_like(A, n1, n - n1)
    _gemm!(W2, _triu_t(view(Tm, 1:n1, 1:n1)), W)
    _gemm!(A2, _qr_opA(_QrVr(A1, z, o), ws, n - n1), W2; sub=true)
    _geqrt3!(view(A, n1+1:m, n1+1:n), view(Tm, n1+1:n, n1+1:n), ws; leaf)
    # T12 = −T1 (V1ᵀ V2) T2 (V2 has rows n1+1:m, where V1 is A1 itself)
    X = _zeros_like(A, n1, n - n1)
    _gemm!(X, _qr_opA(_QrCols(view(A, n1+1:m, 1:n1)), ws, n - n1), _QrVr(view(A, n1+1:m, n1+1:n), z, o))
    Y = _zeros_like(A, n1, n - n1)
    _gemm!(Y, _triu_copy(view(Tm, 1:n1, 1:n1)), X)
    T12 = view(Tm, 1:n1, n1+1:n)
    _set_zero!(T12)
    _gemm!(T12, Y, _triu_copy(view(Tm, n1+1:n, n1+1:n)); sub=true)
    nothing
end

_setel!(A::AbstractMatrix, i, j, x) = (A[i, j] = x; nothing)

"""
Panel width at or below which the blocked `qr_ozaki!` factors MultiFloat panels column by column (`_geqr2_team!`).
Measured 2026-12-12 12:02 (M6, 8 threads, results/m6_2026-12-12_qr_leaf.tsv): blocked QR 8–19% faster at 8 than with
none (4 and 16 in between); BigFloat 19–25% faster (12:30, 16 the same, 32 slower). The same leaf in `method=:left` was
3–17% slower for MultiFloat at n = 1000–2000 (its panels run beside background tasks, and the team waits for
threads), so `:left` keeps none for MultiFloat (`_qr_leaf_left`).
"""
const _QR_LEAF = Ref(8)

"""
Leaf of the panels of `method=:left` for BigFloat (`_qr_leaf_left`; MultiFloat: none). Measured 2026-12-12 12:32 (M6,
8 threads, results/m6_2026-12-12_qr_leaf_bf.tsv): BigFloat 212 bits n = 600 and 1000 18% and 13% faster, 512 bits
n = 400 7% faster at 8 (16 the same as 8).
"""
const _QR_LEAF_LEFT = Ref(8)
_qr_leaf_left(::Type{BigFloat}) = _QR_LEAF_LEFT[]
# MultiFloat (A/B). 8 with the team of `_team_phases`, 2026-12-12 22:39 (M6, 4 threads, load 5–6): `qr!` M = 1000 / 2000
# x2 1.04 / 1.03, x4 1.07 / 0.92 times as fast, and other bits than with none
const _QR_LEAF_LEFT_MF = Ref(0)
_qr_leaf_left(::Type) = _QR_LEAF_LEFT_MF[]

"""
Unblocked QR of a panel A (m×n, m ≥ n) with its T (LAPACK geqr2 + larft, the same output as `_geqrt3!`), for
MultiFloat elements. A team of tasks splits the rows and meets twice per column (`_team_phases`): after the partial sums
of squares (the last task makes the reflector, as `_larfg!`) and after the partial products vᵀA[:, c] and V[:, p]ᵀv
(the last task updates row j and the column of T). The sum of squares of the next column is taken in the same pass as
the update. The recursive `_geqrt3!` did these with small products: 2026-12-12 11:58 (M6, 8 threads, Float64x2,
1000 × 8) 394 µs, 49 µs per column.
"""
function _geqr2_team!(A::AbstractMatrix{E}, Tm::AbstractMatrix{E}) where {E}
    m, n = size(A)
    nt = clamp(m * n ÷ _lu_work_unit(A), 1, Threads.nthreads())
    rng = collect(Iterators.partition(1:m, cld(m, nt))); nt = length(rng)
    ss = zeros(E, nt); w = zeros(E, n, nt); u = zeros(E, n, nt)       # partial sums of each task
    W = zeros(E, n); U = zeros(E, n); τs = zeros(E, n); st = Ref((zero(E), true))
    function step1!(j)                                                # the reflector of column j
        s = ss[1]; for t in 2:nt; s += ss[t]; end
        α = @inbounds A[j, j]
        if _squares_ok(s, α)
            β = -copysign(sqrt(α * α + s), α)
            τs[j] = (β - α) / β; st[] = (inv(α - β), true)
            @inbounds A[j, j] = β
        else                                                          # zero, or out of range: `_larfg!` scales
            τs[j] = _larfg!(view(A, j:m, j)); st[] = (zero(E), false)
        end
    end
    function step2!(j)                                                # row j, and column j of T
        τ = τs[j]
        @inbounds for c in j+1:n
            x = A[j, c]; for t in 1:nt; x += w[c, t]; end
            W[c] = x * τ; A[j, c] -= W[c]
        end
        _setel!(Tm, j, j, τ)
        @inbounds for p in 1:j-1
            x = A[j, p]; for t in 1:nt; x += u[p, t]; end
            U[p] = x
        end
        @inbounds for p in 1:j-1
            x = zero(E); for q in p:j-1; x += Tm[p, q] * U[q]; end
            _setel!(Tm, p, j, -τ * x)
        end
    end
    function chunk!(k, t)                                             # phase k of task t (`_team_phases`)
        r = rng[t]
        if k == 0                                                     # the sum of squares of column 1
            s = zero(E); @inbounds for i in max(first(r), 2):last(r); s += A[i, 1] * A[i, 1]; end
            ss[t] = s
        elseif isodd(k)                                               # column j scaled, vᵀA[:, c] and V[:, p]ᵀv
            j = (k + 1) >> 1
            sc, scale = st[]
            rr = max(first(r), j + 1):last(r)
            @inbounds begin
                for c in j+1:n; w[c, t] = zero(E); end
                for p in 1:j-1; u[p, t] = zero(E); end
                for i in rr
                    scale && (A[i, j] *= sc)
                    v = A[i, j]
                    for c in j+1:n; w[c, t] += v * A[i, c]; end
                    for p in 1:j-1; u[p, t] += A[i, p] * v; end
                end
            end
        else                                                          # the update by column j, the sum of squares of j + 1
            j = k >> 1
            rr = max(first(r), j + 1):last(r)
            s = zero(E)
            @inbounds for i in rr
                v = A[i, j]
                for c in j+1:n; A[i, c] -= v * W[c]; end
                i > j + 1 && (s += A[i, j+1] * A[i, j+1])
            end
            ss[t] = s
        end
    end
    _team_phases(chunk!, k -> k == 0 ? step1!(1) : isodd(k) ? step2!((k + 1) >> 1) : step1!((k >> 1) + 1), 2n, nt)
end

"""
Phases k = 0:nph−1 of a team of nt: chunk!(k, t) for t ∈ 1:nt, then serial!(k) once, before phase k + 1. With
`_HELP_FIRST[]` the (k, t) are taken from an atomic counter by the calling task and nt − 1 helpers (`_help_first`'s
rule: the caller does not wait for a helper that no thread has started, as a busy thread would make a barrier wait);
else nt tasks, task t running chunk!(k, t) and meeting at a barrier (the last one runs serial!(k)). Each (k, t) does
the same operations either way, so the results are the same.
"""
function _team_phases(chunk!, serial!, nph::Int, nt::Int)
    if nt == 1
        for k in 0:nph-1; chunk!(k, 1); serial!(k); end
    elseif !_HELP_FIRST[]
        bar = _Barrier(nt)
        @sync for t in 1:nt
            Threads.@spawn for k in 0:nph-1; chunk!(k, t); _lu_bwait(() -> serial!(k), bar); end
        end
    else
        tot = nph * nt
        tick = Threads.Atomic{Int}(0); done = Threads.Atomic{Int}(0); upto = Threads.Atomic{Int}(nt)
        err = Threads.Atomic{Int}(0); errs = Vector{Any}(undef, 1)
        go(c) = try
            chunk!((c - 1) ÷ nt, (c - 1) % nt + 1)
        catch e
            Threads.atomic_cas!(err, 0, 1) == 0 && (errs[1] = e); upto[] = -1   # (stops the others taking more)
        finally
            Threads.atomic_add!(done, 1)
        end
        function claim()                                              # a ticket of an open phase (0: none now)
            while (c = tick[]) < upto[]
                Threads.atomic_cas!(tick, c, c + 1) == c && return c + 1
            end
            0
        end
        function help()
            spins = 0
            while tick[] < tot && err[] == 0
                c = claim()
                if c > 0
                    go(c); spins = 0
                else                                                  # (the caller's serial step)
                    spins += 1
                    spins >= 4096 ? (yield(); spins = 0) : ccall(:jl_cpu_pause, Cvoid, ())
                end
            end
        end
        for _ in 2:nt; Threads.@spawn help(); end
        for k in 0:nph-1
            while (c = claim()) > 0; go(c); end
            while done[] < tick[] || (err[] == 0 && done[] < (k + 1) * nt)
                ccall(:jl_cpu_pause, Cvoid, ()); GC.safepoint()
            end
            err[] == 0 || throw(errs[1])
            serial!(k)
            upto[] = min((k + 2) * nt, tot)
        end
    end
    nothing
end

"""
As `_geqr2_team!` for BigFloat: in place with MPFR at the precision of A's elements (the partial sums of each task are
its own BigFloats); the reflector's scalars as in `_larfg!`.
"""
function _geqr2_team!(A::AbstractMatrix{BigFloat}, Tm::AbstractMatrix{BigFloat})
    m, n = size(A); pr = _prec(A)
    nt = clamp(m * n ÷ _lu_work_unit(A), 1, Threads.nthreads())
    rng = collect(Iterators.partition(1:m, cld(m, nt))); nt = length(rng)
    nb() = BigFloat(0; precision=pr)
    z0 = nb()
    ss = [nb() for _ in 1:nt]; w = [nb() for _ in 1:n, _ in 1:nt]; u = [nb() for _ in 1:n, _ in 1:nt]
    W = [nb() for _ in 1:n]; U = [nb() for _ in 1:n]; τs = Vector{BigFloat}(undef, n)
    st = Ref((z0, false)); acc = nb()
    function step1!(j)                                                # the reflector of column j (`_larfg!`)
        s = acc; mpfr_set!(s, ss[1]); for t in 2:nt; mpfr_add!(s, s, ss[t]); end
        if iszero(s)
            τs[j] = nb(); st[] = (z0, false)
        else
            α = @inbounds A[j, j]
            β, τs[j], sc = _larfg_scalars(α, s, pr)
            st[] = (sc, true)
            mpfr_set!(α, β)
        end
    end
    function step2!(j)                                                # row j, and column j of T
        τ = τs[j]
        @inbounds for c in j+1:n
            x = W[c]; mpfr_set!(x, A[j, c]); for t in 1:nt; mpfr_add!(x, x, w[c, t]); end
            mpfr_mul!(x, x, τ); mpfr_sub!(A[j, c], A[j, c], x); mpfr_neg!(x, x)   # W[c] = −τ vᵀA[:, c]
        end
        _setel!(Tm, j, j, τ)
        @inbounds for p in 1:j-1
            x = U[p]; mpfr_set!(x, A[j, p]); for t in 1:nt; mpfr_add!(x, x, u[p, t]); end
        end
        @inbounds for p in 1:j-1
            x = nb(); for q in p:j-1; mpfr_fma!(x, _el(Tm, p, q), U[q], x); end
            mpfr_mul!(x, x, τ); mpfr_neg!(x, x)
            Tm[p, j] = x
        end
    end
    function chunk!(k, t)                                             # as in the MultiFloat method
        r = rng[t]; s = ss[t]
        if k == 0
            mpfr_set!(s, z0)
            @inbounds for i in max(first(r), 2):last(r); x = A[i, 1]; mpfr_fma!(s, x, x, s); end
        elseif isodd(k)
            j = (k + 1) >> 1
            sc, scale = st[]
            rr = max(first(r), j + 1):last(r)
            @inbounds begin
                for c in j+1:n; mpfr_set!(w[c, t], z0); end
                for p in 1:j-1; mpfr_set!(u[p, t], z0); end
                for i in rr
                    v = A[i, j]
                    scale && mpfr_mul!(v, v, sc)
                    for c in j+1:n; y = w[c, t]; mpfr_fma!(y, v, A[i, c], y); end
                    for p in 1:j-1; y = u[p, t]; mpfr_fma!(y, A[i, p], v, y); end
                end
            end
        else
            j = k >> 1
            rr = max(first(r), j + 1):last(r)
            mpfr_set!(s, z0)
            @inbounds for i in rr
                v = A[i, j]
                for c in j+1:n; y = A[i, c]; mpfr_fma!(y, v, W[c], y); end
                if i > j + 1; y = A[i, j+1]; mpfr_fma!(s, y, y, s); end
            end
        end
    end
    _team_phases(chunk!, k -> k == 0 ? step1!(1) : isodd(k) ? step2!((k + 1) >> 1) : step1!((k >> 1) + 1), 2n, nt)
end

_setel!(A::AbstractMatrix{BigFloat}, i, j, x::BigFloat) = (y = BigFloat(; precision=precision(x)); mpfr_set!(y, x); A[i, j] = y; nothing)

_set_zero!(A::AbstractMatrix{T}) where {T} = (A .= zero(T); nothing)

function _set_zero!(A::AbstractMatrix{BigFloat})
    p = isempty(A) ? precision(BigFloat) : _prec(A)
    @inbounds for j in axes(A, 2), i in axes(A, 1); A[i, j] = BigFloat(0; precision=p); end
    nothing
end

"""
C ← (I − V T Vᵀ)ᵀ C (trans=true) or (I − V T Vᵀ) C. V (m×k) is read from P (unit diagonal, zero above it, the
entries below the diagonal of P), T is k×k upper triangular. W and W2 (k×n) are work arrays, set to zero here; ws as
in `_qr_opA`.
"""
function _apply_block_reflector!(C::AbstractMatrix{E}, P::AbstractMatrix{E}, Tm::AbstractMatrix{E}; trans::Bool,
                                 W::AbstractMatrix{E}=_zeros_like(C, size(P, 2), size(C, 2)),
                                 W2::AbstractMatrix{E}=_zeros_like(C, size(P, 2), size(C, 2)),
                                 ws::Vector{E}=E[]) where {E}
    k = size(P, 2); n = size(C, 2)
    (k == 0 || n == 0) && return C
    z, o = _zero_one(P)
    _fill_zero!(W); _gemm!(W, _qr_opA(_QrVc(P, z, o), ws, n), C)
    _fill_zero!(W2); _gemm!(W2, trans ? _triu_t(Tm) : _triu_copy(Tm), W)
    _gemm!(C, _qr_opA(_QrVr(P, z, o), ws, n), W2; sub=true)
    C
end

"""
Default block size of `qr_ozaki!` for k = min(m, n) columns. The update of the trailing matrix A₂ −= V (T (Vᵀ A₂)) has
inner length nb, and with Ozaki II its rate is about nb ÷ (conversion seconds per element of A₂), so larger blocks are
faster until the panels dominate: measured best (Apple M6, 8 threads, Float64x2/x4, BigFloat 512) nb = 128 for
k = 500–1000 and 256 for k = 2000, 1.4–1.6× faster than 64 at k = 2000 (benchmark/factor/qr_nb.jl,
docs/design/factor_theory.md).
"""
_qr_nb(k::Int) = k >= 1536 ? 256 : k >= 384 ? 128 : 64

# Left-looking path with SME residue products: methods in qr_left_sme.jl (`_qr_left_sme!(A, Tm; nb, times)`).
function _qr_left_sme! end

const _QR_NB = 64               # default panel width of `method=:left`

# `method=:auto` takes the left-looking path from this many columns (m ≥ n, nb = 0). Measured (Apple M6, 8 threads,
# 2026-12-11 21:05, left ÷ blocked time): k = 150 x2 1.26, x4 1.01; k = 300 x2 0.94, x4 0.94, BigFloat 512 0.98;
# k = 500 0.75 / 0.81 / 0.93; k = 1000–4000 0.78–0.93 (x2, x4, BigFloat 512), with the same accuracy (test/qr_left.jl,
# docs/design/factor_theory.md). The left path needs up to about 2 times the matrix more memory than the blocked one
# (peak RSS growth of one call, 2026-12-12 02:20: x2 M = 2000 0.40 against 0.39 GB, M = 4000 1.34 against 0.95 GB; x4
# M = 2000 1.09 against 0.82 GB).
const _QR_LEFT_MIN = 256

# `method=:auto` also needs the memory the left path keeps besides A (`_qr_left_bytes`) to be at most this fraction of
# the machine's memory, `Sys.total_memory()`. A fixed share keeps the choice the same from call to call (the free memory
# changes, and on macOS it leaves out memory the system can reclaim). Apple M6 with 32 GiB: the left path up to about
# M = 10700 for Float64x2 and 7900 for Float64x4 (7000 and 5100 before the stores were shared, 2026-12-12; 8500 and 6000
# before the lookahead of X, 2026-12-11).
const _QR_LEFT_MEMFRAC = Ref(0.25)

"""
Bytes the left-looking QR keeps besides A at its peak (the end of the factorization; `src/factor/qr_left_sme.jl`):
residues (Int16 per prime) of V by rows and of T by columns and by rows (m k − k²/2 + k²), the rows of V by columns and
of A's columns that later products still read (they share one store whose other rows go back to the system: about
(m − k) k at the end), so (2mk − k²/2)·primes·2 bytes; the SME products' sums and packed operands (Int64 sums of m + 2k
rows and 64 columns and of m rows and 16 columns, four packed B operands and three column stores of 64 vectors, all per
prime); T and X from the lookahead in one k×k matrix in extended precision. For x2 and m = k = 2000 / 4000 this gives
0.36 / 1.25·10⁹ bytes (0.67 / 2.69·10⁹ before 2026-12-12); the peak RSS grows by 0.40 / 1.34·10⁹ bytes (0.73 / 2.63·10⁹
before), against 0.39 / 0.95·10⁹ on the blocked path: both also hold the work arrays of the Ozaki products
(`gemm_ozaki!`), left out here.
"""
function _qr_left_bytes(A::AbstractMatrix)
    m, n = size(A); k = min(m, n)
    nm = length(_crt_params(_nbits(A), m; pbits=16).p)
    el = eltype(A) === BigFloat ? 48 + 8cld(_prec(A), 64) : sizeof(eltype(A))
    nbp = _SME_NR * cld(_QR_NB, _SME_NR)
    res = 2.0 * m * k - Float64(k)^2 / 2
    work = Float64(m + 2k) * nbp * 8 + 16.0 * m * 8 + Float64(m) * (4nbp + 3 * _QR_NB) * 2
    (2res + work) * nm + Float64(k)^2 * el
end

"Whether `qr_ozaki!` can take `method=:left`: BigFloat or Float64xN elements and SME residue products (`has_sme`)."
_qr_left_ok(A) = eltype(A) <: Union{BigFloat,MultiFloat{Float64}} && has_sme()

"""
    qr_ozaki!(A; nb=0, method=:auto, times=nothing) -> T

Overwrite A (m×n) with its Householder QR factorization: R in the upper triangle, reflector vectors V below it (LAPACK geqrt layout).
T (min(nb, k) × k, k = min(m, n); 1 × 0 for k = 0) holds the triangular factors per block: for columns k1:k2,
Q_b = I − V_b T_b V_bᵀ with T_b = T[1:k2−k1+1, k1:k2]. BigFloat: computed at the precision of the elements, whatever
`precision(BigFloat)` is (both methods, since 2026-12-12; `LinearAlgebra.qr` first gives A the current precision). NaN, ±Inf and
BigFloat exponents beyond ±2^40 make `:left` and `:auto` use `:blocked`.
Q = Q₁ Q₂ ⋯. Both the panels and the updates use matrix products (Ozaki scheme).

`method`:
- `:auto` (default): `:left` when it can be taken (below) with at least 256 columns and nb = 0, and the memory it keeps
  besides A (about (2mk + k²)·2·primes bytes plus k² elements; x2 at m = n = 4000: 1.9 GB) is at most a quarter of
  `Sys.total_memory()`; otherwise `:blocked`.
- `:blocked`: right-looking; each block reflector is applied to the remaining columns. The default nb grows
  with the size (64, 128 from 384 columns, 256 from 1536).
- `:left`: left-looking with the residues of all earlier reflectors kept (one compact WY pair, SME int16 products;
  src/factor/qr_left_sme.jl), default nb = 64. Taken for BigFloat or Float64xN elements with SME (`has_sme()`), m ≥ n
  and more than nb columns; otherwise the blocked path runs (with its own default nb when nb = 0). `times` (a Dict)
  receives its phases.
Both give the same layout, so `qr_mulQ!` and `qr_Q` work on either result.
"""
function qr_ozaki!(A::AbstractMatrix{E}; nb::Int=0, method::Symbol=:auto, times=nothing) where {E}
    _bf_outer(A) && return _bf_entry(() -> qr_ozaki!(A; nb, method, times), A)
    method in (:auto, :blocked, :left) || throw(ArgumentError("unknown method $method (:auto, :blocked, :left)"))
    m, n = size(A); k = min(m, n)
    nb >= 0 || throw(ArgumentError("nb must be positive (0: the default)"))
    if method === :auto
        method = nb == 0 && k >= _QR_LEFT_MIN && m >= n && _qr_left_ok(A) &&
                 _qr_left_bytes(A) <= _QR_LEFT_MEMFRAC[] * Sys.total_memory() ? :left : :blocked
    end
    # `:left` makes its own residues (NaN, ±Inf, BigFloat exponents beyond ±2^40 would count as 0): such A is blocked
    if method === :left && m >= n && _qr_left_ok(A) && k > (nb > 0 ? nb : _QR_NB) && _allfinite(A)
        nbl = nb > 0 ? nb : _QR_NB
        return _qr_left_sme!(A, _zeros_like(A, nbl, k); nb=nbl, times)
    end
    nb = nb > 0 ? nb : _qr_nb(k)
    Tm = _zeros_like(A, min(nb, max(k, 1)), k)
    nw = n - min(nb, k)                                       # work arrays of the updates (k×n of the first, reused)
    Wb = _zeros_like(A, min(nb, k), max(nw, 0)); W2b = _zeros_like(A, min(nb, k), max(nw, 0)); ws = E[]
    for k1 in 1:nb:k
        k2 = min(k1 + nb - 1, k); w = k2 - k1 + 1
        P = view(A, k1:m, k1:k2)
        Tb = view(Tm, 1:w, k1:k2)
        _geqrt3!(P, Tb, ws; leaf=_QR_LEAF[])
        if k2 < n
            _apply_block_reflector!(view(A, k1:m, k2+1:n), P, Tb; trans=true, W=view(Wb, 1:w, 1:n-k2),
                                    W2=view(W2b, 1:w, 1:n-k2), ws)
        end
    end
    Tm
end

"""
    qr_mulQ!(B, QR, T; trans=false) -> B

B ← Q B (Qᵀ B with `trans=true`) using the result of `qr_ozaki!`. B has m rows (else DimensionMismatch).
"""
function qr_mulQ!(B::AbstractMatrix{E}, A::AbstractMatrix{E}, Tm::AbstractMatrix{E}; trans::Bool=false) where {E}
    _bf_outer(B) && return _bf_entry(() -> qr_mulQ!(B, A, Tm; trans), B)
    m, n = size(A); k = min(m, n); nb = size(Tm, 1)
    size(B, 1) == m || throw(DimensionMismatch("B has $(size(B, 1)) rows, Q is $m × $m"))
    size(Tm, 2) == k && (k == 0 || 1 <= size(Tm, 1) <= k) ||
        throw(DimensionMismatch("T is $(size(Tm)), the factorization of a $m × $n matrix has $k reflectors"))
    K = _qr_mulQ_join(nb, size(B, 2))                         # columns of reflectors per product (a multiple of nb)
    blocks = collect(1:K:k)
    order = trans ? blocks : reverse(blocks)
    ws = E[]
    # work arrays of the blocks, made once for BigFloat (2 K n new elements per block took 0.36–0.62 t_g at 4 threads);
    # Float64xN keeps the arrays per block (made once, x4 at 1 thread was 1.015 times slower 06:28)
    reuse = _QR_MULQ_WREUSE[] && eltype(B) === BigFloat
    Wb = reuse ? _zeros_like(B, min(K, k), size(B, 2)) : B; W2b = reuse ? _zeros_like(B, min(K, k), size(B, 2)) : B
    tj(k1) = (k2 = min(k1 + K - 1, k); w = k2 - k1 + 1;
              w <= nb ? view(Tm, 1:w, k1:k2) : _qr_tjoin(view(A, k1:m, k1:k2), Tm, k1, nb))
    # the joined T of up to nt blocks at a time, in parallel (each depends on A and Tm only; the same values)
    nt = _QR_TJOIN_PAR[] && K > nb ? Threads.nthreads() : 1
    Tbs = Vector{Any}(undef, length(order))
    for (i, k1) in enumerate(order)
        k2 = min(k1 + K - 1, k); w = k2 - k1 + 1
        P = view(A, k1:m, k1:k2)
        if nt > 1 && !isassigned(Tbs, i)
            js = i:min(i + nt - 1, length(order))
            @sync for j in js; Threads.@spawn (Tbs[j] = tj(order[j])); end
        end
        Tb = nt > 1 ? Tbs[i] : tj(k1)
        nt > 1 && (Tbs[i] = nothing)                          # (free it)
        if reuse
            _apply_block_reflector!(view(B, k1:m, :), P, Tb; trans, W=view(Wb, 1:w, :), W2=view(W2b, 1:w, :), ws)
        else
            _apply_block_reflector!(view(B, k1:m, :), P, Tb; trans, ws)
        end
    end
    B
end

# true: `qr_mulQ!` makes the work arrays W, W₂ (K × n) once for all blocks when B is BigFloat; false: per block (the
# same values)
const _QR_MULQ_WREUSE = Ref(true)

# true: `qr_mulQ!` with more than one thread computes the joined T (`_qr_tjoin`) of up to nthreads blocks at a time, the
# blocks in parallel (nthreads K² elements kept at once); false: each block's T just before its products (the same
# values). The T of one block is a few small products that scale poorly over the threads. M = 1000, 4 threads, the T
# of the 4 blocks: x4 0.0849 → 0.0640 s, BigFloat 512 0.1482 → 0.0957 s (0.34 t_g each 07:28).
# Quiet, whole calls: Q B, Qᵀ B, `qr_Q` 0.958–0.969 (x4), 0.921–0.984 (BigFloat 512), bits equal (docs/design/t1_qr.md 07:58).
const _QR_TJOIN_PAR = Ref(true)

# `qr_mulQ!` joins the panels of the factorization into block reflectors of this many columns (rounded down to a
# multiple of the panel width), when B has at least `_QR_MULQ_JOIN_COLS[]` columns; 0 applies each panel as stored.
# Each product converts the rows of B below the block once (Ozaki scheme), so B is converted k/K times instead of k/nb
# times, for K² (m − k₁) more multiply-adds per block (its T, `_qr_tjoin`) and the zeros of the wider V.
const _QR_MULQ_JOIN = Ref(256)
const _QR_MULQ_JOIN_COLS = Ref(64)
_qr_mulQ_join(nb::Int, n::Int) =
    _QR_MULQ_JOIN[] > nb && n >= _QR_MULQ_JOIN_COLS[] ? nb * (_QR_MULQ_JOIN[] ÷ nb) : nb

"""
T (w×w) of the block reflector I − V T Vᵀ = Q_a Q_{a+1} ⋯ of the panels in P (V below its diagonal, the first panel at
column k1 of the factorization) from their T in Tm (nb rows): T = [T₁ T₁₂; 0 T₂] with T₁₂ = −T₁ (V₁ᵀ V₂) T₂, split at
panel boundaries, V₁ᵀ V₂ from one product S = VᵀV.
"""
_qr_tjoin(P::AbstractMatrix, Tm::AbstractMatrix, k1::Int, nb::Int) =
    _QR_TJOIN_WIDE[] && _qr_twide(P) !== nothing ? _qr_tjoin_wide(P, Tm, k1, nb) : _qr_tjoin_at(P, Tm, k1, nb)

function _qr_tjoin_at(P::AbstractMatrix{E}, Tm::AbstractMatrix{E}, k1::Int, nb::Int) where {E}
    w = size(P, 2); z, o = _zero_one(P)
    S = _zeros_like(Tm, w, w)
    _gemm!(S, _QrVc(P, z, o), _QrVr(P, z, o))
    Tb = _zeros_like(Tm, w, w)
    _qr_tjoin!(Tb, S, Tm, k1, nb)
    Tb
end

# The joined T is computed in BigFloat with 64 more bits than the elements (`_qr_twide`; MultiFloats has no products
# beyond 4 limbs) and rounded once: at the precision of the elements the roundings of S and of the T₁₂ products made
# the x4 error of Q B 1.2 times that of the panels (M = 1000, 96 columns: 1.648 → 2.003·10⁻⁶⁴; with the joined T
# exact and rounded once, 1.615·10⁻⁶⁴).
const _QR_TJOIN_WIDE = Ref(true)
_qr_twide(::AbstractMatrix{MultiFloat{Float64,N}}) where {N} = 53N + 64
_qr_twide(A::AbstractMatrix{BigFloat}) = _prec(A) + 64
_qr_twide(::AbstractMatrix) = nothing

# A as BigFloat with p bits, in parallel over columns: exact for BigFloat elements of ≤ p bits and for MultiFloat
# elements whose limbs span ≤ p bits (limbs with wide gaps are rounded once to p bits, far below the elements' ulp)
function _qr_widen(A::AbstractMatrix, p::Int)
    W = Matrix{BigFloat}(undef, size(A))
    _foreach_chunk(axes(A, 2)) do js
        @inbounds for j in js, i in axes(A, 1); W[i, j] = _bf_widen(A[i, j], p); end
    end
    W
end
_bf_widen(x::BigFloat, p::Int) = BigFloat(x; precision=p)
function _bf_widen(x::MultiFloat{Float64,N}, p::Int) where {N}
    y = BigFloat(x._limbs[1]; precision=p)
    for l in 2:N
        ccall((:mpfr_add_d, :libmpfr), Int32, (Ref{BigFloat}, Ref{BigFloat}, Cdouble, Int32), y, y, x._limbs[l], 0)
    end
    y
end

# A as BigFloat with p bits, rows lo(j):hi(j) of each column j only (the other entries are left undefined)
function _qr_widen(A::AbstractMatrix, p::Int, lo, hi)
    W = Matrix{BigFloat}(undef, size(A))
    _foreach_chunk(axes(A, 2)) do js
        @inbounds for j in js, i in lo(j):hi(j); W[i, j] = _bf_widen(A[i, j], p); end
    end
    W
end

# true: `_qr_tjoin_wide` computes only the blocks V₁ᵀ V₂ of S that the split reads (`_qr_tjoin_v!`; 24,576 of the
# 65,536 entries for K = 256, nb = 64) and widens only the entries of V and T they read; false: all of S = VᵀV.
const _QR_TJOIN_SBLK = Ref(true)

function _qr_tjoin_wide(P::AbstractMatrix{E}, Tm::AbstractMatrix{E}, k1::Int, nb::Int) where {E}
    w = size(P, 2); p = _qr_twide(P)
    Tw = setprecision(BigFloat, p) do
        _QR_TJOIN_SBLK[] || return _qr_tjoin_at(_qr_widen(P, p), _qr_widen(view(Tm, :, k1:k1+w-1), p), 1, nb)
        # V below the diagonal, from row nb + 1 in the first panel (its diagonal block is never in a V₁ᵀ V₂);
        # T of each panel: its upper triangle
        Vw = _qr_widen(P, p, j -> (j <= nb ? nb : j) + 1, _ -> size(P, 1))
        Tmw = _qr_widen(view(Tm, :, k1:k1+w-1), p, _ -> 1, j -> j - nb * ((j - 1) ÷ nb))
        Tb = _zeros_like(Tmw, w, w)
        _qr_tjoin_v!(Tb, Vw, Tmw, 1, nb, BigFloat(0; precision=p), BigFloat(1; precision=p))
        Tb
    end
    _qr_tround(Tw, P)
end

# The joined T rounded once to the element type of P, in parallel over columns with `_QR_TROUND_PAR[]` (the same
# values; serial it took 0.32–0.33 t_g of x4 Q B at 4 threads, M = 1000)
const _QR_TROUND_PAR = Ref(true)
function _qr_tround(Tw::AbstractMatrix{BigFloat}, P::AbstractMatrix{E}) where {E}
    q = E === BigFloat ? _prec(P) : 0
    _QR_TROUND_PAR[] || return E === BigFloat ? BigFloat[BigFloat(x; precision=q) for x in Tw] : E.(Tw)
    R = Matrix{E}(undef, size(Tw))
    _foreach_chunk(axes(Tw, 2)) do js
        @inbounds for j in js, i in axes(Tw, 1); R[i, j] = E === BigFloat ? BigFloat(Tw[i, j]; precision=q) : E(Tw[i, j]); end
    end
    R
end

function _qr_tjoin!(Tb::AbstractMatrix{E}, S::AbstractMatrix{E}, Tm::AbstractMatrix{E}, k1::Int, nb::Int) where {E}
    w = size(Tb, 1)
    if w <= nb                                                # one panel: its T (BigFloat: elements shared, read only)
        @inbounds for j in 1:w, i in 1:j; Tb[i, j] = Tm[i, k1 + j - 1]; end
        return nothing
    end
    h = nb * cld(cld(w, nb), 2)
    _qr_tjoin!(view(Tb, 1:h, 1:h), view(S, 1:h, 1:h), Tm, k1, nb)
    _qr_tjoin!(view(Tb, h+1:w, h+1:w), view(S, h+1:w, h+1:w), Tm, k1 + h, nb)
    Y = _zeros_like(Tb, h, w - h)                             # T₁ (V₁ᵀ V₂)
    _gemm!(Y, _triu_copy(view(Tb, 1:h, 1:h)), view(S, 1:h, h+1:w))
    T12 = view(Tb, 1:h, h+1:w)
    _set_zero!(T12)
    _gemm!(T12, Y, _triu_copy(view(Tb, h+1:w, h+1:w)); sub=true)
    nothing
end

# `_qr_tjoin!` with each block V₁ᵀ V₂ of S computed where it is read. V holds the columns of Tb from the row of its
# first column on (unit diagonal V[j, j]); V₂ is zero above its diagonal, so V₁ᵀ V₂ sums over the rows below h only.
function _qr_tjoin_v!(Tb::AbstractMatrix{E}, V::AbstractMatrix{E}, Tm::AbstractMatrix{E}, k1::Int, nb::Int,
                      z::E, o::E) where {E}
    w = size(Tb, 1)
    if w <= nb                                                # one panel: its T (BigFloat: elements shared, read only)
        @inbounds for j in 1:w, i in 1:j; Tb[i, j] = Tm[i, k1 + j - 1]; end
        return nothing
    end
    h = nb * cld(cld(w, nb), 2); mv = size(V, 1)
    _qr_tjoin_v!(view(Tb, 1:h, 1:h), view(V, :, 1:h), Tm, k1, nb, z, o)
    _qr_tjoin_v!(view(Tb, h+1:w, h+1:w), view(V, h+1:mv, h+1:w), Tm, k1 + h, nb, z, o)
    S12 = _zeros_like(Tb, h, w - h)                           # V₁ᵀ V₂
    _gemm!(S12, _QrCols(view(V, h+1:mv, 1:h)), _QrVr(view(V, h+1:mv, h+1:w), z, o))
    Y = _zeros_like(Tb, h, w - h)                             # T₁ (V₁ᵀ V₂)
    _gemm!(Y, _triu_copy(view(Tb, 1:h, 1:h)), S12)
    T12 = view(Tb, 1:h, h+1:w)
    _set_zero!(T12)
    _gemm!(T12, Y, _triu_copy(view(Tb, h+1:w, h+1:w)); sub=true)
    nothing
end

"""
    qr_Q(QR, T; thin=true) -> Q

Q as a matrix (m×min(m,n) if thin, else m×m).
"""
function qr_Q(A::AbstractMatrix{E}, Tm::AbstractMatrix{E}; thin::Bool=true) where {E}
    m, n = size(A); c = thin ? min(m, n) : m
    Q = _zeros_like(A, m, c)
    o = E === BigFloat ? BigFloat(1; precision=_prec(A)) : one(E)
    for i in 1:c
        E === BigFloat ? mpfr_set!(Q[i, i], o) : (Q[i, i] = o)
    end
    qr_mulQ!(Q, A, Tm)
end

# Panel columns on the digits of WideFloats.jl: methods in qr_wide.jl.
const _WIDE_QR = Ref(true)
const _WIDE_QR_LEAF = Ref(32)        # widest panel factored there (n = 1000, 4 threads: 10–20% faster than 16)
function _geqr2_wide! end
function _wide_qr end
