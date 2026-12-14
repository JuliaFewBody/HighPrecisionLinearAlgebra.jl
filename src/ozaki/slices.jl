# Ozaki scheme I (error-free splitting into slices), on the same integer representation as the residue scheme.
#
# Row i of A gets the scale 2^{e_i} and the integer N_ik = round(A_ik 2^{B−e_i}) (|N| ≤ 2^B, B = bits + ⌈log2 K⌉ + 8,
# exactly as in Ozaki scheme II). N is split into s balanced slices of β bits, N = Σ_{a=1}^{s} N^{(a)} 2^{β(s−a)} with
# −2^{β−1} ≤ N^{(a)} < 2^{β−1} (slice 1 is the most significant). Then
#     Z = N_A N_B = Σ_d S_d 2^{β(2s−d)},   S_d = Σ_{a+b=d} N_A^{(a)} N_B^{(b)},   d = 2 … 2s.
# Each S_d is one exact product: the slices of A are stacked along the inner dimension in the order a = 1 … s, those of B
# in the order b = s … 1, so the pairs a + b = d are one contiguous block of n_d·K inner indices on both sides
# (n_d = min(d − 1, 2s + 1 − d) pairs).
#
# - Float64 dgemm: β is the largest with K·s·2^{2β−2} < 2^53, so every S_d is exact (about (53 − log2 K − log2 s)/2 bits).
# - SME int16 → int64: β = 16 (slices are Int16), sums exact in Int64.
# With `exact = true` all d ≤ 2s are computed (s² slice products, Z is the same integer as in Ozaki II, so the results are
# bit-identical). Otherwise (the triangular scheme) the inputs are rounded to B' = βs − 2 ≥ B bits, so that the top slice
# is full, and d ≤ s + 2 is kept (s(s+1)/2 + s − 1 slice products): the dropped terms are below s·K·2^{B'−β}, far below the
# input rounding K·2^{B'}, so the error bound is that of Ozaki II. (Keeping only d ≤ s + 1, the classical scheme, would
# add up to (s − 1)·K·2^{B'}, i.e. lose log2 s bits.)
#
# Z is assembled from the S_d into 16-bit digit sums and rounded once into the target by the reconstruction code of the
# residue scheme (`_crt_digits!`, `_crt_store!`).

"Constants of Ozaki scheme I."
struct _SliceParams
    B::Int        # bits of the input integers (as in `_CrtParams`)
    β::Int        # bits per slice
    s::Int        # slices per input integer
    dmax::Int     # largest a + b computed (2s: exact; s + 1: triangular)
    nin::Int      # 16-bit input digits
    nq::Int       # 16-bit output digits (two's complement)
end

"""
`_SliceParams(bits, K; β=0, exact=false)`: β = 0 chooses the largest β for exact Float64 dgemm sums; give β = 16 for the
SME int16 path.
"""
function _SliceParams(bits::Int, K::Int; β::Int=0, exact::Bool=false)
    lk = ceil(Int, log2(max(K, 2)))
    B = bits + lk + 8
    if β == 0
        β = 26
        while K * cld(B + 2, β) * 2.0^(2β - 2) >= 2.0^53
            β -= 1
        end
    end
    s = cld(B + 2, β)                                     # balanced slices hold |N| ≤ 2^B < 2^{βs−1}
    exact || (B = β * s - 2)                              # full top slice
    dmax = exact ? 2s : min(2s, s + 2)
    nq = max(cld(2B + lk + 6, 16), (β * (2s - 2)) ÷ 16 + 6)
    _SliceParams(B, β, s, dmax, cld(B, 16), nq)
end

"Number of slice pairs (a, b) with a + b = d."
_npairs(sp::_SliceParams, d::Int) = min(d - 1, 2sp.s + 1 - d)

"First a of the pairs with a + b = d."
_alo(sp::_SliceParams, d::Int) = max(1, d - sp.s)

"""
Balanced β-bit slices of the integer Σ_q sg·PC[row, q]·2^{16(q−1)} (16-bit digit sums, possibly signed or ≥ 2^16), written
to F[off(a) + k, col] for a = 1 … s with off(a) = (a−1)K (rev = false) or (s−a)K (rev = true).
"""
@inline function _slice_one!(F, k::Int, col::Int, PC, row::Int, sg::Float64, nin::Int, β::Int, s::Int, K::Int, rev::Bool)
    acc = Int64(0); q = 1; half = Int64(1) << (β - 1); mask = (Int64(1) << β) - 1
    @inbounds for t in 0:s-1                               # t = s − a: slice a covers bits [βt, βt + β)
        while q <= nin && 16(q - 1) < β * (t + 1)
            acc += unsafe_trunc(Int64, sg * PC[row, q]) << (16(q - 1) - β * t)
            q += 1
        end
        r = acc & mask; r >= half && (r -= mask + 1)
        a = s - t
        F[(rev ? s - a : a - 1) * K + k, col] = Float64(r)
        acc = (acc - r) >> β
    end
    nothing
end

"""
Slices of the rows `rows` of x(i, k) = get(i, k) (k ∈ 1:K) into F[(stacked slice)·K + k, i] (see `_slice_one!`); e[i] is
the scale (as in `_gres_rows!`). `rt` provides the digit scratch.
"""
function _slice_rows!(F, e, get::G, rows, K, sp::_SliceParams, rt::_ResTmp, v::Val, fixed::Bool, rev::Bool;
                      neg::Bool=false) where {G}
    B = sp.B; nin = sp.nin; sg = rt.sg; sn = neg ? -1.0 : 1.0
    rb = max(1, size(rt.PC, 1) ÷ K)
    @inbounds for grp in Iterators.partition(rows, rb)
        n = length(grp) * K
        PC = view(rt.PC, 1:n, :)
        _digit_rows!(PC, sg, e, get, grp, K, B, nin, rt.pcs, v, fixed)
        for (r, i) in enumerate(grp)
            o = (r - 1) * K
            for k in 1:K
                _slice_one!(F, k, i, PC, o + k, sn * sg[o+k], nin, sp.β, sp.s, K, rev)
            end
        end
    end
    nothing
end

"Scratch for the digits of slices (inner length ≤ nb)."
_ResTmp(sp::_SliceParams, nb::Int) = _ResTmp(zeros(sp.nin), zeros(nb, sp.nin), zeros(nb, 0), zeros(nb))

"Slices of rows `rows` in parallel (row chunks over the threads); `neg` slices −x."
function _slices!(F, e, get::G, rows, K, sp::_SliceParams, rts; rev::Bool=false, neg::Bool=false) where {G}
    n = min(length(rts), length(rows))
    n == 0 && return nothing
    v = Val(get(first(rows), 1) isa MultiFloat)
    @sync for (slot, rr) in enumerate(Iterators.partition(rows, cld(length(rows), n)))
        Threads.@spawn _slice_rows!(F, e, get, rr, K, sp, rts[slot], v, false, rev; neg)
    end
    nothing
end

"""
A[r0 + i, c] −= Z_i 2^{e[i]+fj−2B} for i = 1..nr, where Z_i = Σ_d S[i, d] 2^{β(2s−d)} (S[i, d − 1] holds S_d, exact integers in
Float64 or Int64). The digits of Z are summed into tmp.acc and rounded once into A (`_crt_store!`).
"""
function _slice_sub_block!(A, r0, c, nr, e, fj, sp::_SliceParams, tmp::_CrtTmp, S, dlast::Int=sp.dmax)
    fj == typemin(Int) && return nothing
    acc = tmp.acc; nq = sp.nq
    @inbounds for k in 1:nq, i in 1:nr; acc[i, k] = 0.0; end
    @inbounds for d in 2:dlast                  # S[:, d − 1] for d > dlast are zero (not computed)
        o = sp.β * (2sp.s - d); q0 = o >> 4; sh = o & 15
        for i in 1:nr
            v = S[i, d-1]
            iszero(v) && continue
            w = Int128(v isa Int64 ? v : unsafe_trunc(Int64, v)) << sh
            lo = w % UInt64
            acc[i, q0+1] += Float64(lo & 0xffff); acc[i, q0+2] += Float64((lo >> 16) & 0xffff)
            acc[i, q0+3] += Float64((lo >> 32) & 0xffff); acc[i, q0+4] += Float64(lo >> 48)
            acc[i, q0+5] += Float64((w >> 64) % Int64)
        end
    end
    _crt_store!(A, r0, c, nr, e, fj, sp, tmp, _crt_digits!(acc, tmp.s, nr, nq)...)
    nothing
end

"""
Largest slice index a ∈ 1:s with a nonzero digit in the packed slices `P` (`np` panels of s blocks of `len` digits, slice
a in block a − 1, or s − a with `rev`), 0 if all are zero. Inputs with fewer significant bits than the type (Float64
values in a Float64x4, small integers) have zero low slices, whose products need not be computed.
"""
function _top_slice(P::Vector{Int16}, np::Int, s::Int, len::Int, rev::Bool)
    for a in s:-1:1
        σ = rev ? s - a : a - 1
        found = Threads.Atomic{Bool}(false)
        Threads.@threads for p in 0:np-1
            found[] && continue
            o = (p * s + σ) * len
            nz = false
            @inbounds for t in o+1:o+len; nz |= P[t] != 0; end
            nz && (found[] = true)
        end
        found[] && return a
    end
    0
end

"""
Pack the stacked slices F[σK + k, idx] (σ = 0 … s−1, k ∈ 1:K, idx ∈ 1:n ≤ w) as panel `pnl` (0-based) of w indices for the
SME kernel: slice block σ of the panel holds kg = ⌈K/4⌉ groups, P[(pnl·s + σ)·kg·4w + g·4w + 32u + 4r + q + 1] =
F[σK + 4g + q + 1, 8u + r + 1] (zero beyond K and n), so consecutive slice blocks form one longer inner dimension.
"""
function _sme_pack_stacked!(P::Vector{Int16}, pnl::Int, F::AbstractMatrix{Float64}, K::Int, n::Int, w::Int, s::Int)
    kg = cld(K, 4)
    @inbounds for σ in 0:s-1
        off = (pnl * s + σ) * kg * 4w
        for u in 0:(w÷8)-1, r in 0:7
            idx = 8u + r + 1; base = off + 32u + 4r + 1
            for k in 0:4kg-1
                g, q = divrem(k, 4)
                P[base + g * 4w + q] = idx <= n && k < K ? unsafe_trunc(Int16, F[σ * K + k + 1, idx]) : Int16(0)
            end
        end
    end
    P
end

"""
Slices of the n vectors x(i, ·) = get(i, k) (k ∈ 1:K) packed for the SME kernel in panels of w vectors, stacked in the
order a = 1 … s (rev = false) or s … 1 (rev = true); e[i] receives the scales. Panels are distributed over the threads.
"""
function _sme_slices!(P::Vector{Int16}, e::AbstractVector{Int}, get::G, n::Int, K::Int, sp::_SliceParams, w::Int;
                      rev::Bool=false, neg::Bool=false) where {G}
    np = cld(n, w)
    np == 0 && return P
    v = Val(get(1, 1) isa MultiFloat)
    next = Threads.Atomic{Int}(0)
    @sync for _ in 1:min(Threads.nthreads(), np)
        Threads.@spawn begin
            F = Matrix{Float64}(undef, sp.s * K, w); rt = _ResTmp(sp, K)
            while (pnl = Threads.atomic_add!(next, 1)) < np
                i0 = pnl * w; nr = min(w, n - i0)
                _slice_rows!(F, view(e, i0+1:i0+nr), (i, k) -> get(i0 + i, k), 1:nr, K, sp, rt, v, false, rev; neg)
                _sme_pack_stacked!(P, pnl, F, K, nr, w, sp.s)
            end
        end
    end
    P
end
