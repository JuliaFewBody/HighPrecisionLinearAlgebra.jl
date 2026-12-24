# LU, solves and products of complex MultiFloat matrices, eight rows at a time (2026-12-25). LinearAlgebra's elimination
# works on one element at a time: a complex Float64x4 multiply-add took 446 ns there and 38 ns here (one AVX-512 core).
#
# The matrix is copied to blocks of 8 rows: P[r, l, b, j] is limb l (1:N the real part, N+1:2N the imaginary part) of the
# element in row 8(b − 1) + r and column j. Rows beyond the last are zero. Row ranges start at a multiple of 8, except in
# the 8 × 8 diagonal blocks, whose finished rows are kept by a mask.

const _CMF{N} = Complex{MultiFloat{Float64,N}}
const _V8 = Vec{8,Float64}
const _MV{N} = MultiFloatVec{8,Float64,N}

struct _Lanes{N}
    P::Array{Float64,4}
    m::Int
end
_Lanes{N}(m::Int, n::Int) where {N} = _Lanes{N}(zeros(8, 2N, cld(m, 8), n), m)

Base.@propagate_inbounds _lget(A::_Lanes{N}, i::Int, j::Int) where {N} =
    (r = (i - 1) & 7 + 1; b = (i - 1) >> 3 + 1;
     Complex(MultiFloat{Float64,N}(ntuple(l -> A.P[r, l, b, j], Val(N))), MultiFloat{Float64,N}(ntuple(l -> A.P[r, N+l, b, j], Val(N)))))
Base.@propagate_inbounds function _lset!(A::_Lanes{N}, z::_CMF{N}, i::Int, j::Int) where {N}
    r = (i - 1) & 7 + 1; b = (i - 1) >> 3 + 1
    for l in 1:N; A.P[r, l, b, j] = real(z)._limbs[l]; A.P[r, N+l, b, j] = imag(z)._limbs[l]; end
end

function _lanes(A::AbstractMatrix{_CMF{N}}) where {N}
    L = _Lanes{N}(size(A)...)
    _par_rows(1:size(A, 2), size(A, 1)) do js
        @inbounds for j in js, i in axes(A, 1); _lset!(L, A[i, j], i, j); end
    end
    L
end
function _unlanes!(A::AbstractMatrix{_CMF{N}}, L::_Lanes{N}) where {N}
    _par_rows(1:size(A, 2), size(A, 1)) do js
        @inbounds for j in js, i in axes(A, 1); A[i, j] = _lget(L, i, j); end
    end
    A
end

# the 8 numbers of block b, column j; the same number 8 times
@inline _loff(A::_Lanes{N}, b, j) where {N} = 16N * ((b - 1) + size(A.P, 3) * (j - 1))
@inline function _vget(A::_Lanes{N}, b::Int, j::Int) where {N}
    o = _loff(A, b, j)
    (_MV{N}(ntuple(l -> vload(_V8, A.P, o + 8l - 7), Val(N))), _MV{N}(ntuple(l -> vload(_V8, A.P, o + 8(N + l) - 7), Val(N))))
end
@inline function _vset!(A::_Lanes{N}, z, b::Int, j::Int) where {N}
    o = _loff(A, b, j)
    for l in 1:N; vstore(z[1]._limbs[l], A.P, o + 8l - 7); vstore(z[2]._limbs[l], A.P, o + 8(N + l) - 7); end
end
@inline _vsame(z::_CMF{N}) where {N} = (_MV{N}(map(_V8, real(z)._limbs)), _MV{N}(map(_V8, imag(z)._limbs)))
@inline _vmul(x, y) = (x[1] * y[1] - x[2] * y[2], x[1] * y[2] + x[2] * y[1])
@inline _vsub(x, y) = (x[1] - y[1], x[2] - y[2])
@inline _vpick(k::Vec{8,Bool}, x::_MV{N}, y::_MV{N}) where {N} = _MV{N}(ntuple(l -> vifelse(k, x._limbs[l], y._limbs[l]), Val(N)))
@inline _vpick(k::Vec{8,Bool}, x::Tuple, y::Tuple) = (_vpick(k, x[1], y[1]), _vpick(k, x[2], y[2]))
const _V8I = Vec{8,Int}(ntuple(identity, 8))

"C[bs, j] −= A[bs, ks] B[ks, j] for j ∈ js (bs: blocks of 8 rows)."
function _lv_gemm!(C::_Lanes{N}, A::_Lanes{N}, B::_Lanes{N}, bs, ks, js) where {N}
    f(cols) = @inbounds for j in cols, k0 in first(ks):8:last(ks)
        k1 = min(k0 + 7, last(ks))
        for b in bs
            x = _vget(C, b, j)
            for k in k0:k1; x = _vsub(x, _vmul(_vget(A, b, k), _vsame(_lget(B, k, j)))); end
            _vset!(C, x, b, j)
        end
    end
    (isempty(bs) || isempty(ks) || isempty(js)) && return nothing
    Threads.nthreads() == 1 || 8 * length(bs) * length(ks) * length(js) < _CLU_PAR ? f(js) : _foreach_chunk(f, js)
    nothing
end
const _CLU_PAR = 4096          # complex multiply-adds from which threads are used

_lblocks(r) = isempty(r) ? (1:0) : ((first(r) - 1) >> 3 + 1:(last(r) - 1) >> 3 + 1)

"""
C[rs, js] −= A[rs, ks] B[ks, js]: eight rows at a time, or for large blocks as real Ozaki products (`_cx_gemm!`).
"""
function _l_gemm!(C::_Lanes{N}, A::_Lanes{N}, B::_Lanes{N}, rs, ks, js) where {N}
    _clu_ozaki(N, length(rs), length(js), length(ks)) || return _lv_gemm!(C, A, B, _lblocks(rs), ks, js)
    _cx_gemm!(MultiFloat{Float64,N}, (i, j) -> _lget(C, rs[i], js[j]), (i, j, z) -> _lset!(C, z, rs[i], js[j]),
              (i, k) -> _lget(A, rs[i], ks[k]), (k, j) -> _lget(B, ks[k], js[j]), length(rs), length(js), length(ks), true)
    nothing
end
# Complex multiply-adds from which the Ozaki product is faster (one AVX-512 core: Float64x2 160³, x3 45³, x4 30³); more
# threads help the plain product more. Both products are correct at any size.
_clu_ozaki(N, m, n, k) = min(m, n, k) >= 8 &&
    m * n * k >= (N == 2 ? 4.0e6 : N == 3 ? 9.0e4 : 2.7e4) * (1 + 0.7 * (min(Threads.nthreads(), 8) - 1))

"B[rs, js] ← L⁻¹ B[rs, js], L the unit lower triangle of A[rs, rs]; the length of rs is a multiple of 8 or rs ends the matrix."
function _l_lower!(B::_Lanes{N}, A::_Lanes{N}, rs, js) where {N}
    n = length(rs)
    if n <= 8
        b = (first(rs) - 1) >> 3 + 1
        f(cols) = @inbounds for j in cols
            x = _vget(B, b, j)
            for k in 1:n-1
                _vset!(B, x, b, j); y = _vsame(_lget(B, rs[k], j))
                x = _vpick(_V8I > k, _vsub(x, _vmul(_vget(A, b, rs[k]), y)), x)
            end
            _vset!(B, x, b, j)
        end
        Threads.nthreads() == 1 || 64 * length(js) < _CLU_PAR ? f(js) : _foreach_chunk(f, js)
        return nothing
    end
    h = 8 * cld(n, 16); r1 = rs[1:h]; r2 = rs[h+1:end]
    _l_lower!(B, A, r1, js); _l_gemm!(B, A, B, r2, r1, js); _l_lower!(B, A, r2, js)
end

"B[rs, js] ← U⁻¹ B[rs, js], U the upper triangle of A[rs, rs]."
function _l_upper!(B::_Lanes{N}, A::_Lanes{N}, rs, js) where {N}
    n = length(rs)
    if n <= 8
        b = (first(rs) - 1) >> 3 + 1
        f(cols) = @inbounds for j in cols, k in n:-1:1
            y = _cdiv(_lget(B, rs[k], j), _lget(A, rs[k], rs[k])); _lset!(B, y, rs[k], j)
            k == 1 && continue
            x = _vget(B, b, j)
            _vset!(B, _vpick(_V8I < k, _vsub(x, _vmul(_vget(A, b, rs[k]), _vsame(y))), x), b, j)
        end
        Threads.nthreads() == 1 || 64 * length(js) < _CLU_PAR ? f(js) : _foreach_chunk(f, js)
        return nothing
    end
    h = 8 * cld(n, 16); r1 = rs[1:h]; r2 = rs[h+1:end]
    _l_upper!(B, A, r2, js); _l_gemm!(B, A, B, r1, r2, js); _l_upper!(B, A, r1, js)
end

"a / b, with b scaled by a power of 2 so that |b|² neither overflows nor underflows."
function _cdiv(a::_CMF{N}, b::_CMF{N}) where {N}
    m = max(abs(real(b)._limbs[1]), abs(imag(b)._limbs[1]))
    (iszero(m) || !isfinite(m)) && return a / b
    s = ldexp(1.0, -clamp(exponent(m), -1000, 1000)); c = conj(b) * s
    (a * (c / real(c * conj(c)))) * s
end

"Exchange rows i and p in the columns js."
function _l_swap!(A::_Lanes{N}, i::Int, p::Int, js) where {N}
    i == p && return nothing
    r = (i - 1) & 7 + 1; b = (i - 1) >> 3 + 1; r2 = (p - 1) & 7 + 1; b2 = (p - 1) >> 3 + 1; P = A.P
    @inbounds for j in js, l in 1:2N; P[r, l, b, j], P[r2, l, b2, j] = P[r2, l, b2, j], P[r, l, b, j]; end
end

"Partial pivoting on |Re| + |Im| (leading limbs, as LAPACK's izamax) in the columns cs (≤ 8, first at a multiple of 8, plus 1)."
function _l_panel!(A::_Lanes{N}, cs, ipiv::Vector{Int}) where {N}
    m = A.m; info = 0; P = A.P; nb = size(P, 3)
    @inbounds for (q, j) in enumerate(cs)
        j > m && break
        p = j; best = -1.0
        for i in j:m
            r = (i - 1) & 7 + 1; b = (i - 1) >> 3 + 1; v = abs(P[r, 1, b, j]) + abs(P[r, N+1, b, j])
            v > best && (best = v; p = i)
        end
        ipiv[j] = p; _l_swap!(A, j, p, cs)
        d = _lget(A, j, j)
        iszero(d) && (info == 0 && (info = j); continue)
        d = _vsame(_cdiv(one(d), d)); b0 = (j - 1) >> 3 + 1; keep = _V8I > (j - 1) & 7 + 1
        for b in b0:nb
            x = _vget(A, b, j); y = _vmul(x, d)
            b == b0 && (y = _vpick(keep, y, x)); _vset!(A, y, b, j)
        end
        for c in j+1:last(cs)
            u = _vsame(_lget(A, j, c))
            for b in b0:nb
                x = _vget(A, b, c); y = _vsub(x, _vmul(_vget(A, b, j), u))
                b == b0 && (y = _vpick(keep, y, x)); _vset!(A, y, b, c)
            end
        end
    end
    info
end

function _l_lu!(A::_Lanes{N}, cs, ipiv::Vector{Int}) where {N}
    n = length(cs)
    n <= 8 && return _l_panel!(A, cs, ipiv)
    h = 8 * cld(n, 16); c1 = cs[1:h]; c2 = cs[h+1:end]
    info = _l_lu!(A, c1, ipiv)
    for i in c1; i <= A.m && _l_swap!(A, i, ipiv[i], c2); end
    _l_lower!(A, A, c1, c2)
    last(c1) < A.m || return info
    _l_gemm!(A, A, A, last(c1)+1:A.m, c1, c2)
    info2 = _l_lu!(A, c2, ipiv)
    for i in c2; i <= A.m && _l_swap!(A, i, ipiv[i], c1); end
    info != 0 ? info : info2
end

function lu_ozaki!(A::AbstractMatrix{_CMF{N}}; kw...) where {N}
    m, n = size(A); k = min(m, n); ipiv = collect(1:k)
    k == 0 && return ipiv, 0
    L = _lanes(A); info = _l_lu!(L, 1:k, ipiv)
    if n > k
        for i in 1:k; _l_swap!(L, i, ipiv[i], k+1:n); end
        _l_lower!(L, L, 1:k, k+1:n)
    end
    _unlanes!(A, L)
    ipiv, info
end

function lu_solve!(B::AbstractVecOrMat{_CMF{N}}, LU::AbstractMatrix{_CMF{N}}, ipiv::Vector{Int}) where {N}
    n = LinearAlgebra.checksquare(LU)
    size(B, 1) == n == length(ipiv) ||
        throw(DimensionMismatch("B has $(size(B, 1)) rows, the factorization $n × $n with $(length(ipiv)) pivots"))
    all(p -> 1 <= p <= n, ipiv) || throw(ArgumentError("ipiv has entries outside 1:$n"))
    (n == 0 || isempty(B)) && return B
    Bm = B isa AbstractVector ? reshape(B, :, 1) : B
    L = _lanes(LU); X = _lanes(Bm); js = 1:size(Bm, 2)
    for i in 1:n; _l_swap!(X, i, ipiv[i], js); end
    _l_lower!(X, L, 1:n, js); _l_upper!(X, L, 1:n, js)
    _unlanes!(Bm, X)
    B
end

"C ± A B eight rows at a time, for blocks too small for the Ozaki product."
function _cx_small!(C::AbstractMatrix{_CMF{N}}, A::AbstractMatrix{_CMF{N}}, B::AbstractMatrix{_CMF{N}}, sub::Bool) where {N}
    M, K = size(A); n = size(B, 2)
    _MATMUL[] === :ozaki && return false
    _MATMUL[] !== :naive && _clu_ozaki(N, M, n, K) && return false
    X = _lanes(C); Bl = _lanes(B)
    sub || (Bl.P .*= -1)
    _lv_gemm!(X, _lanes(A), Bl, _lblocks(1:M), 1:K, 1:n)
    _unlanes!(C, X)
    true
end

# WideFloat elements: the recursion of lu.jl with the products of gemm_complex.jl. BigFloat goes through WideFloat when
# there is a size for its precision.
_absgt(x::Complex{T}, y::Complex{T}) where {T<:_HPAnyReal} = abs(real(x)) + abs(imag(x)) > abs(real(y)) + abs(imag(y))

_cx_wide(A) = (k = _wide_size(_prec(A)); k === nothing ? nothing : WideFloat{_WIDE_SIZES[k]})
_cx_to(::Type{T}, A) where {T} = _cx_setall!((i, j) -> (z = A[i, j]; Complex(T(real(z)), T(imag(z)))), Matrix{Complex{T}}(undef, size(A, 1), size(A, 2)))
_cx_back!(A, W, prec) = _cx_setall!((i, j) -> (z = W[i, j]; Complex(BigFloat(real(z); precision=prec), BigFloat(imag(z); precision=prec))), A)

function lu_ozaki!(A::AbstractMatrix{Complex{BigFloat}}; leaf::Int=16)
    k = min(size(A)...); T = _cx_wide(A)
    k == 0 && return collect(1:0), 0
    if T === nothing || !_allfinite(A)
        ipiv = collect(1:k); info = _lu_rec!(A, 1, k, ipiv, leaf)
        size(A, 2) > k && (_swaprows!(A, ipiv, 1:k, k+1:size(A, 2)); trsm_lower_unit!(view(A, 1:k, k+1:size(A, 2)), view(A, 1:k, 1:k)))
        return ipiv, info
    end
    W = _cx_to(T, A); ipiv, info = lu_ozaki!(W; leaf)
    _cx_back!(A, W, _prec(A))
    ipiv, info
end

function lu_solve!(B::AbstractVecOrMat{Complex{BigFloat}}, LU::AbstractMatrix{Complex{BigFloat}}, ipiv::Vector{Int})
    n = LinearAlgebra.checksquare(LU)
    size(B, 1) == n == length(ipiv) ||
        throw(DimensionMismatch("B has $(size(B, 1)) rows, the factorization $n × $n with $(length(ipiv)) pivots"))
    (n == 0 || isempty(B)) && return B
    Bm = B isa AbstractVector ? reshape(B, :, 1) : B; T = _cx_wide(LU)
    if T === nothing || !_allfinite(LU) || !_allfinite(Bm)
        return invoke(lu_solve!, Tuple{AbstractVecOrMat{S},AbstractMatrix{S},Vector{Int}} where {S}, B, LU, ipiv)
    end
    W = _cx_to(T, Bm); lu_solve!(W, _cx_to(T, LU), ipiv)
    _cx_back!(Bm, W, _prec(Bm))
    B
end

# LinearAlgebra: `lu(A)`, `A \ B`, `inv(A)`, `det(A)` of dense complex matrices.
function LinearAlgebra.lu!(A::StridedMatrix{Complex{T}}, ::LinearAlgebra.RowMaximum; check::Bool=true,
                           allowsingular::Bool=false) where {T<:_HPAnyReal}
    _MATMUL[] === :generic && return LinearAlgebra.generic_lufact!(A, LinearAlgebra.RowMaximum(); check, allowsingular)
    check && LinearAlgebra.LAPACK.chkfinite(A)
    T === BigFloat && (p = precision(BigFloat); map!(z -> Complex(_bf_copy(real(z), p), _bf_copy(imag(z), p)), A, A))
    ipiv, info = lu_ozaki!(A)
    check && info > 0 && !allowsingular && throw(SingularException(info))
    LinearAlgebra.LU{Complex{T},typeof(A),typeof(ipiv)}(A, ipiv, info)
end
function LinearAlgebra.ldiv!(F::LinearAlgebra.LU{Complex{T},<:StridedMatrix{Complex{T}}}, B::StridedVecOrMat{Complex{T}}) where {T<:_HPAnyReal}
    LinearAlgebra.checksquare(F.factors)
    F.info > 0 && throw(SingularException(F.info))
    lu_solve!(B, F.factors, convert(Vector{Int}, F.ipiv))
end
