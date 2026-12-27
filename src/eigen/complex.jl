# LinearAlgebra's functions for dense complex matrices: `qr`, `cholesky`, `eigen`, `svd` and what follows from them. The elements are MultiFloat or
# WideFloat; BigFloat goes through WideFloat. Precisions above the largest WideFloat, elements that are not finite, small matrices and
# `set_matmul!(:generic)` take the generic methods, as for real matrices.

"The element type for the work on A, or nothing for the generic methods."
_cx_type(A::AbstractMatrix{Complex{T}}, nmin::Int=_LA_LU_MIN) where {T<:_LReal} = _MATMUL[] === :generic || min(size(A)...) < nmin || !_allfinite(A) ? nothing : T
_cx_type(A::AbstractMatrix{Complex{BigFloat}}, nmin::Int=_LA_LU_MIN) =
    _MATMUL[] === :generic || min(size(A)...) < nmin ? nothing : _cqr_wide(A, precision(BigFloat))
_cx_in(::Type{T}, A::AbstractMatrix{Complex{T}}) where {T} = Matrix(A)
_cx_in(::Type{T}, A::AbstractMatrix{Complex{BigFloat}}) where {T<:WideFloat} = _cx_to(T, A)
_cx_out(::Type{T}, X::AbstractArray{<:Union{T,Complex{T}}}) where {T} = X
_cx_out(::Type{BigFloat}, X::AbstractArray{<:WideFloat}) = BigFloat.(X)
_cx_out(::Type{BigFloat}, X::AbstractArray{<:Complex{<:WideFloat}}) = Complex{BigFloat}.(X)
_cx_put!(A, X) = (copyto!(A, _cx_out(real(eltype(A)), X)); A)
const _CxMat{T} = StridedMatrix{Complex{T}}
const _CxHerm{T} = Hermitian{Complex{T},<:_CxMat{T}}

# --- QR ---
function LinearAlgebra.qr!(A::_CxMat{T}, p::LinearAlgebra.NoPivot) where {T<:_HPAnyReal}
    W = _cx_type(A); W === nothing && return _late(LinearAlgebra.qrfactUnblocked!, A)::LinearAlgebra.QR{Complex{T},typeof(A),Vector{Complex{T}}}
    F = _cx_in(W, A); Tm = qr_ozaki!(F); nb = size(Tm, 1)
    τ = _cx_out(T, [Tm[(j-1)%nb+1, j] for j in 1:min(size(A)...)])
    LinearAlgebra.QR{Complex{T},typeof(A),typeof(τ)}(_cx_put!(A, F), τ)
end
# as for real matrices (ldiv.jl): the order of the columns from LAPACK as far as Float64 can tell, then the generic loop
function LinearAlgebra.qr!(A::_CxMat{T}, p::LinearAlgebra.ColumnNorm) where {T<:_HPAnyReal}
    m, n = size(A); k = min(m, n); W = _cx_type(A)
    A64 = W === nothing ? zeros(ComplexF64, 0, 0) : ComplexF64.(A)
    (W === nothing || !all(isfinite, A64)) && return _late(LinearAlgebra.qrfactPivotedUnblocked!, A)::LinearAlgebra.QRPivoted{Complex{T},typeof(A),Vector{Complex{T}},Vector{Int}}
    R64, _, jp = LinearAlgebra.LAPACK.geqp3!(A64); tol = _QRCP_TRUST * max(m, n) * eps(Float64) * abs(R64[1, 1]); r = 0
    while r < k && abs(R64[r+1, r+1]) > tol; r += 1; end
    r < _LA_LU_MIN && return _late(LinearAlgebra.qrfactPivotedUnblocked!, A)::LinearAlgebra.QRPivoted{Complex{T},typeof(A),Vector{Complex{T}},Vector{Int}}
    pv = Vector{Int}(jp); F = _cx_in(W, A)[:, pv]; A1 = F[:, 1:r]; Tm = qr_ozaki!(A1); nb = size(Tm, 1)
    τ = Vector{Complex{W}}(undef, k); for j in 1:r; τ[j] = Tm[(j-1)%nb+1, j]; end
    F[:, 1:r] = A1
    if r < n
        A2 = F[:, r+1:n]; qr_mulQ!(A2, A1, Tm; trans=true)
        if r < k
            G = _late(LinearAlgebra.qrfactPivotedUnblocked!, view(A2, r+1:m, :)); q = Vector{Int}(G.jpvt)
            A2[1:r, :] = A2[1:r, q]; pv[r+1:n] = pv[r+1:n][q]
            for j in r+1:k; τ[j] = G.τ[j-r]; end
        end
        F[:, r+1:n] = A2
    end
    t = _cx_out(T, τ)
    LinearAlgebra.QRPivoted{Complex{T},typeof(A),typeof(t),Vector{Int}}(_cx_put!(A, F), t, pv)
end
const _CxPackedQ{T} = LinearAlgebra.QRPackedQ{Complex{T},<:_CxMat{T}}
function LinearAlgebra.lmul!(Q::_CxPackedQ{T}, B::StridedVecOrMat{Complex{T}}) where {T<:_HPAnyReal}
    _cx_mulq!(B, Q, false) || _generic(LinearAlgebra.lmul!, Tuple{LinearAlgebra.QRPackedQ,AbstractVecOrMat}, Q, B)
    B
end
function LinearAlgebra.lmul!(aQ::LinearAlgebra.AdjointQ{Complex{T},<:_CxPackedQ{T}}, B::StridedVecOrMat{Complex{T}}) where {T<:_HPAnyReal}
    _cx_mulq!(B, aQ.Q, true) || _generic(LinearAlgebra.lmul!, Tuple{LinearAlgebra.AdjointQ{<:Any,<:LinearAlgebra.QRPackedQ},AbstractVecOrMat}, aQ, B)
    B
end
function _cx_mulq!(B, Q, trans::Bool)
    size(B, 1) == size(Q.factors, 1) || throw(DimensionMismatch("B has $(size(B, 1)) rows, Q is of a matrix with $(size(Q.factors, 1))"))
    W = _cx_type(Q.factors, 1); W === nothing && return false
    X = _cx_in(W, reshape(B, size(B, 1), :)); _allfinite(X) || return false
    _cq_from_tau!(X, _cx_in(W, Q.factors), Complex{W}.(Q.τ), trans); _cx_put!(B, X)
    true
end
# the solution with the smallest norm for m < n, as for real matrices (ldiv.jl)
function LinearAlgebra.ldiv!(F::LinearAlgebra.QR{Complex{T},<:_CxMat{T}}, B::AbstractMatrix{Complex{T}}) where {T<:_HPAnyReal}
    m, n = size(F); W = m >= n || size(B, 1) < n || !(B isa StridedMatrix) ? nothing : _cx_type(F.factors)
    W === nothing && return (_generic(LinearAlgebra.ldiv!, Tuple{LinearAlgebra.QR{Complex{T}},AbstractMatrix{Complex{T}}}, F, B); B)
    lmul!(adjoint(F.Q), view(B, 1:m, :)); P = _cx_in(W, F.factors)
    M = [j <= i ? conj(P[j, i]) : zero(Complex{W}) for i in 1:n, j in 1:m]; Tq = qr_ozaki!(M)                             # Rᴴ = Q₂ R₂
    Y = zeros(Complex{W}, n, size(B, 2)); Y1 = _cx_in(W, view(B, 1:m, :)); _cx_tri_solve!(Y1, (i, j) -> conj(M[j, i]), m, true); Y[1:m, :] = Y1
    _cx_put!(view(B, 1:n, :), qr_mulQ!(Y, M, Tq))
    B
end

# --- triangular solves ---
for (Tri, low) in ((:UpperTriangular, false), (:LowerTriangular, true))
    @eval LinearAlgebra.ldiv!(A::LinearAlgebra.$Tri{Complex{T},<:_CxMat{T}}, B::StridedVecOrMat{Complex{T}}) where {T<:_HPAnyReal} =
        _cx_ldiv!(A, B, (P, i, j) -> P[i, j], $low)
    @eval LinearAlgebra.ldiv!(A::LinearAlgebra.$Tri{Complex{T},<:Adjoint{Complex{T},<:_CxMat{T}}}, B::StridedVecOrMat{Complex{T}}) where {T<:_HPAnyReal} =
        _cx_ldiv!(A, B, (P, i, j) -> conj(P[j, i]), $low)
end
function _cx_ldiv!(A, B::StridedVecOrMat{Complex{T}}, get::G, low::Bool) where {T,G}
    n = size(A, 1); size(B, 1) == n || throw(DimensionMismatch("B has $(size(B, 1)) rows, A is $n × $n"))
    P = parent(A); P isa Adjoint && (P = parent(P)); W = _cx_type(B isa AbstractVector ? P : P)
    X = W === nothing ? nothing : _cx_in(W, reshape(B, n, :))
    (W === nothing || !_allfinite(X)) && return (_generic(LinearAlgebra.ldiv!, Tuple{LinearAlgebra.UpperOrLowerTriangular,AbstractVecOrMat}, A, B); B)
    @inbounds for i in 1:n; iszero(P[i, i]) && throw(SingularException(i)); end
    F = _cx_in(W, P); _cx_put!(B, _cx_tri_solve!(X, (i, j) -> get(F, i, j), n, low))
end

# --- Cholesky ---
function LinearAlgebra.cholesky!(A::_CxHerm{T}, ::LinearAlgebra.NoPivot=LinearAlgebra.NoPivot(); check::Bool=true) where {T<:_HPAnyReal}
    P = parent(A); n = LinearAlgebra.checksquare(P); up = A.uplo == 'U'
    up ? _cx_mirror!(P, true) : _cx_mirror!(P, false)                                                 # the other triangle may be undefined
    W = _cx_type(P)
    W === nothing && return _generic(LinearAlgebra.cholesky!, Tuple{Hermitian{<:Number},LinearAlgebra.NoPivot}, A, LinearAlgebra.NoPivot(); check)::LinearAlgebra.Cholesky{Complex{T},typeof(P)}
    F = _cx_in(W, P); info = chol_lower!(F, Val(:info)); _cx_put!(P, F)
    check && LinearAlgebra.checkpositivedefinite(info)
    LinearAlgebra.Cholesky(P, A.uplo, info)
end
"Fill the lower triangle from the upper one (`fromupper`) or the reverse."
function _cx_mirror!(P::AbstractMatrix, fromupper::Bool)
    n = size(P, 1)
    _par_rows(1:n, n) do js
        @inbounds for j in js
            P[j, j] = real(P[j, j])
            for i in j+1:n; fromupper ? (P[i, j] = conj(P[j, i])) : (P[j, i] = conj(P[i, j])); end
        end
    end
    P
end

# --- Hermitian eigenvalues ---
function eigen_refine(A::AbstractMatrix{Complex{BigFloat}}, B::Union{Nothing,AbstractMatrix{Complex{BigFloat}}}=nothing; X0=nothing, kw...)
    W = _cqr_wide(A, _prec(A)); W === nothing && throw(ArgumentError("eigen_refine: complex elements with at most $(_wide_max_bits()) bits, all finite"))
    λ, X, info = eigen_refine(_cx_to(W, A), B === nothing ? nothing : _cx_to(W, B); X0=X0 === nothing ? nothing : _cx_to(W, X0), kw...)
    setprecision(() -> (_cx_out(BigFloat, λ), _cx_out(BigFloat, X), info), BigFloat, _prec(A))
end
eigen_refine(A::Hermitian; kw...) = eigen_refine(Matrix(A); kw...)
"Whether the numbers of A are in the range of Float64, where the refinements start."
_cx_starts(A) = (m = _maxabs(A); isfinite(m) && (iszero(m) || m > 1e-290))
function _cx_eigen(A::_CxHerm{T}, sortby, kws, nmin::Int=_LA_LU_MIN) where {T}
    P = _cx_mirror!(parent(A), A.uplo == 'U'); n = size(P, 1); by = sortby === nothing ? (;) : (; sortby); W = isempty(kws) ? _cx_type(P, nmin) : nothing
    if W !== nothing
        F = _cx_in(W, P)
        if _cx_starts(F)
            λ, X, info = eigen_refine(F)
            if info.iters < 30 || info.corr <= 64 * n * _eps_of(X)
                p = sortby === nothing ? sortperm(λ) : sortperm(λ; by=sortby)
                return _cx_out(T, λ[p]), _cx_out(T, X[:, p])
            end
        end
    end
    F = _eigen_direct(P; kws..., by...); F.values, F.vectors
end
LinearAlgebra.eigen!(A::_CxHerm{T}; sortby::Union{Function,Nothing}=LinearAlgebra.eigsortby, alg=nothing, kws...) where {T<:_HPAnyReal} =
    LinearAlgebra.Eigen((_cx_eigen(A, sortby, kws)::Tuple{Vector{T},Matrix{Complex{T}}})...)
LinearAlgebra.eigvals!(A::_CxHerm{T}; sortby::Union{Function,Nothing}=LinearAlgebra.eigsortby, alg=nothing, kws...) where {T<:_HPAnyReal} =
    first(_cx_eigen(A, sortby, kws))
LinearAlgebra.eigvals!(A::_CxHerm{T}, irange::UnitRange) where {T<:_HPAnyReal} = sort!(eigvals!(A))[irange]
LinearAlgebra.eigvals!(A::_CxHerm{T}, vl::Real, vu::Real) where {T<:_HPAnyReal} = filter!(x -> vl < x <= vu, sort!(eigvals!(A)))
function LinearAlgebra.eigen!(A::_CxHerm{T}, B::_CxHerm{T}; sortby::Union{Function,Nothing}=nothing) where {T<:_HPAnyReal}
    P = _cx_mirror!(parent(A), A.uplo == 'U'); Q = _cx_mirror!(parent(B), B.uplo == 'U'); n = size(P, 1)
    size(Q, 1) == n || throw(DimensionMismatch("A is $n×$n, B is $(size(Q, 1))×$(size(Q, 2))"))
    W = _cx_type(P, 0); W === nothing || _cx_type(Q, 0) === nothing && (W = nothing)
    W === nothing && throw(ArgumentError("eigen(A, B): complex elements with at most $(_wide_max_bits()) bits, all finite"))
    n == 0 && return LinearAlgebra.GeneralizedEigen(T[], similar(P))
    λ, X, info = eigen_refine(_cx_in(W, P), _cx_in(W, Q))
    info.iters < 30 || info.corr <= 64 * n * _eps_of(X) || throw(ArgumentError(
        "eigen(A, B): the refinement from Float64 did not converge (last correction $(info.corr))"))
    p = sortby === nothing ? sortperm(λ) : sortperm(λ; by=sortby)
    LinearAlgebra.GeneralizedEigen(_cx_out(T, λ[p]), _cx_out(T, X[:, p]))
end
LinearAlgebra.eigvals!(A::_CxHerm{T}, B::_CxHerm{T}; sortby::Union{Function,Nothing}=nothing) where {T<:_HPAnyReal} = eigen!(A, B; sortby).values

# --- SVD ---
function svd_refine(A::AbstractMatrix{Complex{BigFloat}}; kw...)
    W = _cqr_wide(A, _prec(A)); W === nothing && throw(ArgumentError("svd_refine: complex elements with at most $(_wide_max_bits()) bits, all finite"))
    U, σ, V, info = svd_refine(_cx_to(W, A); kw...)
    setprecision(() -> (_cx_out(BigFloat, U), _cx_out(BigFloat, σ), _cx_out(BigFloat, V), info), BigFloat, _prec(A))
end
function LinearAlgebra.svd!(A::_CxMat{T}; full::Bool=false, alg=nothing, atol::Real=0, rtol::Real=0, kws...) where {T<:_HPAnyReal}
    W = full || !iszero(atol) || !iszero(rtol) || !isempty(kws) ? nothing : _cx_type(A)
    if W !== nothing
        F = _cx_in(W, A)
        if _cx_starts(F)
            U, σ, V, info = svd_refine(F)
            if info.iters < 30 || info.corr <= 64 * max(size(A)...) * _eps_of(U)
                p = sortperm(σ; rev=true)
                return LinearAlgebra.SVD(_cx_out(T, U[:, p]), _cx_out(T, σ[p]), _cx_out(T, _ct(V[:, p])))
            end
        end
    end
    _generic(LinearAlgebra.svd!, Tuple{StridedMatrix}, A; full, atol, rtol, kws...)::LinearAlgebra.SVD{Complex{T},T,Matrix{Complex{T}},Vector{T}}
end
LinearAlgebra.svdvals!(A::_CxMat{T}; kws...) where {T<:_HPAnyReal} =
    !isempty(kws) || _cx_type(A) === nothing ? _generic(LinearAlgebra.svdvals!, Tuple{StridedMatrix}, A; kws...)::Vector{T} : svd!(A).S

# --- eigenvalues of general matrices ---
"As `_eigen_general` of a real matrix, without its pairs: X ← X (I + E) from W = X⁻¹ A X; values within 1e−10‖A‖ form a block, which is solved at the end."
function _eigen_general(A::Matrix{Complex{T}}; maxit::Int=12, depth::Int=0) where {T<:_LReal}
    n = size(A, 1); u = _eps_of(A); A64 = ComplexF64.(A); nA = max(opnorm(A64, 1), floatmin(Float64)); C = Complex{T}
    w, _, V64 = LinearAlgebra.LAPACK.geev!('N', 'V', A64)
    blocks, perm = _value_blocks(w, 1e-10 * nA); X = C.(V64[:, perm]); W = X; corr = prev = Inf
    solveW(X) = (F = lu(X; check=false); issuccess(F) ? F \ (A * X) : nothing)
    for it in 1:maxit
        Wn = solveW(X); Wn === nothing && (corr = Inf; break); W = Wn
        E = _block_corrections(W, blocks); corr = _maxabs(E); isfinite(corr) || break
        X = X + X * E
        for c in 1:n; view(X, :, c) ./= sqrt(sum(abs2, view(X, :, c))); end
        if corr^2 <= 64 * n * u
            Wn = solveW(X); Wn === nothing ? (corr = Inf) : (W = Wn)
            break
        end
        it >= 3 && corr > prev / 4 && break
        prev = corr
    end
    isfinite(corr) && corr^2 <= 64 * n * u || throw(ArgumentError(
        "eigen: the refinement from Float64 did not converge (last correction $(corr)): defective eigenvalues are not supported"))
    λ = C[W[i, i] for i in 1:n]
    for b in blocks
        m = length(b); m == 1 && continue
        Wb = W[b, b]; μ = sum(Wb[i, i] for i in 1:m) / m; D = Wb - μ * Matrix{C}(I, m, m); s = _maxabs(D)
        s <= 64 * m * u * nA && (λ[b] .= μ; continue)                                          # equal values: any basis
        sub = depth < 4 ? try _eigen_general(D ./ T(s); maxit, depth=depth + 1) catch e; e isa ArgumentError || rethrow(); nothing end : nothing
        if sub !== nothing
            λ[b] .= μ .+ T(s) .* sub[1]; X[:, b] = X[:, b] * sub[2]
        else
            s <= 1e4 * m * u * nA || throw(ArgumentError("eigen: clustered eigenvalues that are defective are not supported"))
            λ[b] .= μ                                                                          # rounding noise
        end
    end
    for j in 1:n                                                                               # unit norm, the largest component real
        v = view(X, :, j); z = v[argmax(abs.(ComplexF64.(v)))]; v .*= conj(z) / abs(z); v ./= sqrt(sum(abs2, v))
    end
    λ, X
end
"Values closer than δ (single linkage) as ranges of the reordered columns, and the order."
function _value_blocks(z::Vector{ComplexF64}, δ::Float64)
    n = length(z); root = collect(1:n); o = sortperm(z; by=reim)
    find(a) = (while root[a] != a; root[a] = root[root[a]]; a = root[a]; end; a)
    for a in 1:n
        for b in a+1:n                                                                         # (a loop of its own: `break` leaves only this one)
            real(z[o[b]]) - real(z[o[a]]) > δ && break
            abs(z[o[b]] - z[o[a]]) <= δ && (root[find(o[b])] = find(o[a]))
        end
    end
    perm = sort(1:n; by=i -> (find(i), i)); blocks = UnitRange{Int}[]; a = 1
    for k in 2:n+1
        (k > n || find(perm[k]) != find(perm[a])) && (push!(blocks, a:k-1); a = k)
    end
    blocks, perm
end
function LinearAlgebra.eigen!(A::_CxMat{T}; permute::Bool=true, scale::Bool=true, sortby::Union{Function,Nothing}=LinearAlgebra.eigsortby) where {T<:_HPAnyReal}
    n = LinearAlgebra.checksquare(A); n == 0 && return LinearAlgebra.Eigen(Complex{T}[], similar(A))
    LinearAlgebra.ishermitian(A) && return ((λ, X) = eigen!(Hermitian(A); sortby); LinearAlgebra.Eigen(Complex{T}.(λ), X))
    W = _MATMUL[] === :generic ? (T === BigFloat ? _cqr_wide(A, precision(BigFloat)) : T) : _cx_type(A, 0)
    W === nothing && throw(ArgumentError("eigen: complex elements with at most $(_wide_max_bits()) bits, all finite"))
    λ, X = _eigen_general(_cx_in(W, A)); p = sortby === nothing ? (1:n) : sortperm(λ; by=sortby)
    LinearAlgebra.Eigen(_cx_out(T, λ[p]), _cx_out(T, X[:, p]))
end
LinearAlgebra.eigvals!(A::_CxMat{T}; sortby::Union{Function,Nothing}=LinearAlgebra.eigsortby, kws...) where {T<:_HPAnyReal} =
    LinearAlgebra.ishermitian(A) || _cx_type(A) === nothing ? _generic(LinearAlgebra.eigvals!, Tuple{StridedMatrix}, A; sortby, kws...) : eigen!(A; sortby).values
