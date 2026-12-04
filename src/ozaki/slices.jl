# Ozaki scheme with integer slices: an extended-precision product computed exactly as Float64 dgemms.
#
# Column i of A gets a scale 2^{e_i} and is cut into NS slices, A_ki = Σ_s q^{(s)}_ki 2^{e_i − β s} with integers |q| ≤ 2^β.
# For each d = s + t the integer sum G_d = Σ_{s+t=d} Σ_k q^{(s)}_ki r^{(t)}_kj is one dgemm of stacked slices,
# exact as long as K·NS·2^{2β} < 2^53. Only s + t ≤ NS + 1 is kept; the dropped terms are below 2^{−βNS}·K·NS
# relative, and βNS ≥ bits + log2 K + 8.
#
# Parts: slicing (`ozaki_slice!`), the products of slices (`ozaki_gemms!`), and the carry of Σ_d G_d 2^{−βd} into one
# number subtracted from the target (`_ozaki_sub!`).

"""
    oz_params(bits, K) -> (β, NS)

Slice width β and number of slices NS for inner products of length K: the largest β with
2β + ⌈log2 K⌉ + ⌈log2 NS⌉ ≤ 53, and βNS ≥ bits + ⌈log2 K⌉ + 8.
"""
function oz_params(bits::Int, K::Int)
    lk = ceil(Int, log2(max(K, 2)))
    for β in 26:-1:4
        NS = cld(bits + lk + 8, β)
        2β + lk + ceil(Int, log2(max(NS, 2))) <= 53 && return (β, NS)
    end
    error("Ozaki: K=$K is too large")
end

"""
    ozaki_slice!(F, R, e, A, K, NS, β)

Scale each column i of A[1:K, :] by e[i] and write its NS integer slices stacked: row (s−1)K + k of F is slice s,
and row (NS−s)K + k of R (unless R is nothing) is the same slice in reverse order.
"""
function ozaki_slice!(F::AbstractMatrix{Float64}, R, e::Vector{Int}, A::AbstractMatrix{T}, K::Int, NS::Int, β::Int) where {T}
    Threads.@threads for i in 1:size(A, 2)
        ei = _col_scale(A, i, K)
        e[i] = ei
        @inbounds for k in 1:K
            x = A[k, i]
            for s in 1:NS
                q = ei == typemin(Int) ? 0.0 : round(Float64(x * ldexp(1.0, β * s - ei)))
                _put_slice!(F, R, K, NS, s, k, i, q)
                ei == typemin(Int) || (x = x - q * ldexp(1.0, ei - β * s))
            end
        end
    end
    nothing
end

# BigFloat: N = round(x·2^{βNS−e}) as one integer (|N| < 2^{βNS}), then cut |N| into β-bit pieces with the sign.
function ozaki_slice!(F::AbstractMatrix{Float64}, R, e::Vector{Int}, A::AbstractMatrix{<:MPFRArg}, K::Int, NS::Int, β::Int)
    βNS = β * NS
    Threads.@threads for i in 1:size(A, 2)
        ei = _col_scale(A, i, K)
        e[i] = ei
        t = BigFloat(; precision=_nbits(A) + 64)
        z = Base.GMP.MPZ.realloc2(βNS + 128)
        @inbounds for k in 1:K
            if ei == typemin(Int)
                for s in 1:NS; _put_slice!(F, R, K, NS, s, k, i, 0.0); end
                continue
            end
            mpfr_mul_2si!(t, A[k, i], βNS - ei)
            ccall((:mpfr_get_z, :libmpfr), Int32, (Ref{BigInt}, Ref{BigFloat}, Int32), z, t, _RNDN)
            n = Int(abs(z.size)); sg = z.size < 0 ? -1.0 : 1.0
            for s in 1:NS
                _put_slice!(F, R, K, NS, s, k, i, sg * Float64(_getbits(z.d, n, β * (NS - s), β)))
            end
        end
    end
    nothing
end

"Scale of column i: e with max_k |A[k,i]| < 2^e (typemin(Int) if the column is zero)."
function _col_scale(A, i, K)
    mx = 0.0
    @inbounds for k in 1:K
        v = abs(_tod(A[k, i])); v > mx && (mx = v)
    end
    mx == 0.0 ? typemin(Int) : exponent(mx) + 1
end

_tod(x) = Float64(x)

_tod(x::MPFRArg) = _getd(x)

@inline function _put_slice!(F, R, K, NS, s, k, i, q)
    @inbounds F[(s-1)*K+k, i] = q
    R === nothing || (@inbounds R[(NS-s)*K+k, i] = q)
    nothing
end

"""
    ozaki_gemms!(G, FA, RB, K, M1, M2, NS; lower=false)

G[d−1][1:M1, 1:M2] = Σ_{s+t=d} SAₛᵀ SBₜ for d = 2..NS+1. FA holds A's slices in order and RB holds B's in reverse,
so all pairs (s, d−s) are one product of the first (d−1)K rows of FA and the last (d−1)K rows of RB.
`lower=true` computes only column blocks that contain i ≥ j (symmetric updates).
"""
function ozaki_gemms!(G, FA, RB, K::Int, M1::Int, M2::Int, NS::Int; lower::Bool=false, w::Int=256)
    for d in 2:NS+1
        n = d - 1
        a = view(FA, 1:n*K, 1:M1)
        b = view(RB, (NS-n)*K+1:NS*K, 1:M2)
        if lower
            for j0 in 1:w:M2
                jc = j0:min(j0 + w - 1, M2)
                BLAS.gemm!('T', 'N', 1.0, view(a, :, j0:M1), view(b, :, jc), 0.0, view(G[n], j0:M1, jc))
            end
        else
            BLAS.gemm!('T', 'N', 1.0, a, b, 0.0, view(G[n], 1:M1, 1:M2))
        end
    end
    nothing
end

"A[r, c] −= Σ_d G_d[i,j] 2^{ei+fj−βd}."
@inline function _ozaki_sub!(A::AbstractMatrix{T}, r, c, G, i, j, ei, fj, NS, β, tmp) where {T}
    (ei == typemin(Int) || fj == typemin(Int)) && return nothing
    acc = zero(T)
    @inbounds for d in 2:NS+1
        g = G[d-1][i, j]
        g == 0.0 && continue
        acc += T(g) * ldexp(1.0, ei + fj - β * d)
    end
    @inbounds A[r, c] -= acc
    nothing
end

_ozaki_tmp(::Type{T}, β, NS) where {T} = nothing

# BigFloat: carry Σ_d g_d 2^{−βd} (|g_d| < 2^53 integers) from the last slice up into one integer
# N = c·2^{βNS} + Σ_d r_d 2^{β(NS+1−d)} (0 ≤ r_d < 2^β), set it exactly with mpfr_set_z_2exp and subtract once.
struct _OzTmp
    z::BigInt
    t::BigFloat
    L::Vector{UInt64}
end

function _ozaki_tmp(::Type{BigFloat}, β, NS)
    nl = cld(β * NS + 64, 64) + 1
    _OzTmp(Base.GMP.MPZ.realloc2(64nl), BigFloat(; precision=64nl), zeros(UInt64, nl))
end

@inline function _orbits!(L::Vector{UInt64}, v::UInt64, pos::Int)
    k = pos >> 6 + 1; sh = pos & 63
    @inbounds L[k] |= v << sh
    sh > 0 && (@inbounds L[k+1] |= v >> (64 - sh))
    nothing
end

@inline function _ozaki_sub!(A::AbstractMatrix{BigFloat}, r, c, G, i, j, ei, fj, NS, β, tmp::_OzTmp)
    (ei == typemin(Int) || fj == typemin(Int)) && return nothing
    L = tmp.L; nl = length(L)
    fill!(L, 0)
    mask = (Int64(1) << β) - 1
    carry = Int64(0)
    @inbounds for d in NS+1:-1:2
        v = unsafe_trunc(Int64, G[d-1][i, j]) + carry
        _orbits!(L, UInt64(v & mask), β * (NS + 1 - d))
        carry = v >> β
    end
    βNS = β * NS
    neg = carry < 0
    if neg                                   # |N| = (|c| − 1)·2^{βNS} + (2^{βNS} − P)
        nz = false
        @inbounds for k in 1:nl; nz |= L[k] != 0; end
        if nz
            cy = UInt64(1)                   # 2^{βNS} − P = (~P + 1) truncated to βNS bits
            @inbounds for k in 1:nl
                x = ~L[k] + cy
                cy = (cy == 1 && x == 0) ? UInt64(1) : UInt64(0)
                L[k] = x
            end
            kb = βNS >> 6 + 1; sb = βNS & 63
            @inbounds L[kb] &= (UInt64(1) << sb) - 1
            @inbounds for k in kb+1:nl; L[k] = 0; end
            carry = -carry - 1
        else
            carry = -carry
        end
    end
    carry != 0 && _orbits!(L, UInt64(carry), βNS)
    n = nl
    @inbounds while n > 0 && L[n] == 0; n -= 1; end
    n == 0 && return nothing
    z = tmp.z
    @inbounds for k in 1:n; unsafe_store!(z.d, L[k], k); end
    z.size = neg ? -Cint(n) : Cint(n)
    t = tmp.t
    ccall((:mpfr_set_z_2exp, :libmpfr), Int32, (Ref{BigFloat}, Ref{BigInt}, Clong, Int32), t, z, ei + fj - β * (NS + 1), _RNDN)
    x = _el(A, r, c)
    mpfr_sub!(x, x, t)
    nothing
end
