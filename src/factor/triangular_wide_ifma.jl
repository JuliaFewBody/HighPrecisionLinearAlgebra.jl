# `trsm_lower_ozaki!` of WideFloat matrices with IFMA products: left-looking, a few columns of Y per task. Columns are independent, so the
# tasks never wait for each other. The residues of L are made once and shared, and those of X once in every task, in the packed form of the products.
#
# X = L⁻¹Y may grow from row to row, but sums of residues need one scale per column. Each column starts with some room above its first block; if a
# block does not fit, the products so far are subtracted from all rows below, and the residues start again at this block (`seg`).

const _WIDE_TRSM = Ref(true)          # false: by recursion with `gemm_ozaki!`
const _WIDE_TRSM_NB = Ref(48)         # rows of a block, a multiple of 16
const _WIDE_TRSM_W = Ref(48)          # columns of a task, a multiple of 24
const _WIDE_TRSM_MAX = 4096           # rows at a time: the residues of L take 8nm bytes for every element
const _WIDE_TRSM_ROOM = 12            # bits; the D digits have at least 51 more than the numbers
_wide_ifma_trsm(Y, L, n::Int) = _WIDE_TRSM[] && _auto_backend() === :ifma && 128 <= n <= _WIDE_TRSM_MAX && size(Y, 2) >= max(24, n ÷ 45) && _wide_size(_nbits(Y)) !== nothing

"Y[r, :] ← L[r, r]⁻¹Y[r, :], r = k1:k2; false if not done, with Y unchanged."
_trsm_wide_ifma!(Y::AbstractMatrix{WideFloat{D}}, L, k1::Int, k2::Int) where {D} = _trsm_wide_ifma!(view(Y, k1:k2, :), view(L, k1:k2, k1:k2), Val(_WIDE_SIZES[_wide_size(_nbits(Y))]))
function _trsm_wide_ifma!(Y, L, ::Val{H}) where {H}
    M, N = size(Y); T = eltype(Y); w = _wide_ifma(Val(H), M); nm = length(w.p); nb = _WIDE_TRSM_NB[]; nT = cld(M, 16)
    dinv = T[inv(L[i, i]) for i in 1:M]
    all(isfinite, dinv) && _allfinite(Y) && _lower_finite(L) || return false
    nw = min(_WIDE_TRSM_W[], 24cld(N, 24Threads.nthreads())); ns = cld(N, nw); nt = min(Threads.nthreads(), ns)
    K(t) = nb * (16(t - 1) ÷ nb)                                                # columns of L left of the block with tile t
    own = 2_work_size(nb, nw, nm) + _work_size(6, M, nw ÷ 6, nm) + _work_size(16, nb, nm)
    _with_work(sum(t -> _work_size(16, K(t), nm), 1:nT) + nt * own) do work
        o = Ref(0); LT = [_take!(work, o, UInt64, 16, K(t), nm) for t in 1:nT]; eL = fill(typemin(Int), 16nT)
        mem = [(_take!(work, o, UInt64, nb, nw, nm), _take!(work, o, UInt64, nb, nw, nm), _take!(work, o, UInt64, 6, M, nw ÷ 6, nm), _take!(work, o, UInt64, 16, nb, nm)) for _ in 1:nt]
        bufs = [zeros(8 * (H + 3)) for _ in 1:Threads.nthreads()]; l8 = [Matrix{_WCore8{length(zero(T).c.d)}}(undef, nb, nb) for _ in 1:nt]
        _wide_parallel(1:nT, 1) do slot, r                                      # the longest rows first
            for q in r; t = nT + 1 - q; _trsm_residues!(LT, eL, L, t, K(t), w, bufs[slot]); end
        end
        _wide_parallel(1:ns, 1) do slot, r
            for s in r; j0 = nw * (s - 1); _trsm_columns!(Y, L, dinv, j0, min(nw, N - j0), LT, eL, mem[slot], l8[slot], w, bufs[slot]); end
        end
    end
    true
end
_lower_finite(L) = (ok = Threads.Atomic{Bool}(true); Threads.@threads(for j in axes(L, 2); @inbounds all(i -> isfinite(L[i, j]), j:size(L, 1)) || (ok[] = false); end); ok[])

"Residues and scales of the rows of tile t of L, columns 1:K."
function _trsm_residues!(LT, eL, L, t::Int, K::Int, w::_WideIfma{H}, buf) where {H}
    M = size(L, 1); K == 0 && return
    F = _IfmaFactor(LT, 0); st = Ptr{Int64}(pointer(buf))
    GC.@preserve buf L for g in 2t-1:2t
        i0 = 8(g - 1); n = min(8, M - i0)
        n <= 0 && (fill!(view(LT[t], 9:16, :, :), 0); continue)
        for l in 1:n; @inbounds eL[i0+l] = _row_scale((i, k) -> _el(L, i, k), i0 + l, K, Val(false)); end
        ev = _WI(ntuple(l -> (@inline; l <= n && (@inbounds eL[i0+l]) != typemin(Int) ? (@inbounds eL[i0+l]) + 1 : 0), Val(8)))
        for k in 1:K; _keep_residues!(F, nothing, _balance(_fixed_eight(l -> (@inline; _el(L, i0 + l, k)), eltype(L), n, ev, Val(H), st)), g, k, w); end
    end
end

"The columns j0+1:j0+nc of X, from the first row to the last."
function _trsm_columns!(Y::AbstractMatrix{WideFloat{D}}, L, dinv, j0::Int, nc::Int, LT, eL, (Gl, Gh, Bp, R), l8::Matrix{_WCore8{D}}, w::_WideIfma{H}, buf) where {D,H}
    M = size(Y, 1); nb = size(l8, 1); eX = fill(typemin(Int), nc); e = similar(eX); seg = 1
    x = Vector{_WCore8{D}}(undef, nb)
    below!(k1, k2, a, b) = (_trsm_products!(Gl, Gh, LT, Bp, k1, k2, a, b, nc, M, w); _trsm_subtract!(Y, _IfmaSums(Gl, Gh, 0), eL, eX, k1, k2, j0, nc, w))
    for k1 in 1:nb:M
        k2 = min(k1 + nb - 1, M); n = k2 - k1 + 1
        k1 > seg && below!(k1, k2, seg, k1 - 1)
        _leaf_lanes!(l8, L, k1, n, i -> @inbounds dinv[i])
        for g in 1:cld(nc, 8); _leaf_solve!(Y, x, l8, k1, n, j0 + 8(g - 1), min(8, nc - 8(g - 1))); end
        k2 == M && break
        for j in 1:nc; @inbounds e[j] = _row_scale((j, k) -> _el(Y, k1 - 1 + k, j), j0 + j, n, Val(false)); end
        if any(j -> e[j] > eX[j], 1:nc)
            any(!=(typemin(Int)), eX) && for r1 in k2+1:nb:M; below!(r1, min(r1 + nb - 1, M), seg, k1 - 1); end
            seg = k1; for j in 1:nc; eX[j] = e[j] == typemin(Int) ? e[j] : e[j] + _WIDE_TRSM_ROOM; end
        end
        _trsm_keep!(Bp, R, Y, eX, k1, n, j0, nc, w, buf)
        GC.safepoint()
    end
end

"G ← L[k1:k2, a:b]·X[a:b, :] in residues."
function _trsm_products!(Gl, Gh, LT, Bp, k1::Int, k2::Int, a::Int, b::Int, nc::Int, M::Int, w)
    ld, nw, nm = size(Gl); K = b - a + 1; km = _IFMA_KMAX[]; kc = _ifma_kc(K, km); ts = (k1 - 1) >> 4 + 1:(k2 - 1) >> 4 + 1
    GC.@preserve Gl Gh Bp for m in 1:nm, t in ts
        A = LT[t]; i0 = 16(t - first(ts)); pA = pointer(A) + 128 * ((m - 1) * size(A, 2) + a - 1); cnt = 0
        GC.@preserve A for q in 0:kc:K-1
            kn = min(kc, K - q)
            if cnt + kn > km                                                     # reduce before the sums can overflow
                for j in 1:6cld(nc, 6), i in i0+1:i0+16; _ifma_norm!(Gl, Gh, i, j, m, w.cp); end
                cnt = 1
            end
            for jt in 1:cld(nc, 6)
                off = 8 * (i0 + ld * (6(jt - 1) + nw * (m - 1)))
                _ifma_k16x6!(pointer(Gl) + off, pointer(Gh) + off, ld, pA + 128q, pointer(Bp) + 48 * (M * (jt - 1 + (nw ÷ 6) * (m - 1)) + a - 1 + q), kn, q > 0)
            end
            cnt += kn
        end
    end
end

"Y[k1:k2, j0+1:j0+nc] -= G, in the scales eL[i] and eX[j]."
function _trsm_subtract!(Y, G::_IfmaSums, eL, eX, k1::Int, k2::Int, j0::Int, nc::Int, w::_WideIfma{H}) where {H}
    zero_ = ntuple(_ -> _WI(0), Val(H + 2))
    GC.@preserve Y for j in 1:nc
        eb = @inbounds eX[j]; eb == typemin(Int) && continue
        for g in 1:cld(k2 - k1 + 1, 8)
            i0 = k1 - 1 + 8(g - 1); n = min(8, k2 - i0); has = l -> l <= n && (@inbounds eL[i0+l]) != typemin(Int)
            ev = _WI(ntuple(l -> (@inline; has(l) ? (@inbounds eL[i0+l]) + eb + 54 : 0), Val(8)))
            _wide_combine!(Y, nothing, i0, n, j0 + j, _from_fixed(_balance(_sub_sums(zero_, G, g, j, w, nothing)), ev, Val(H)))
        end
    end
end

"The residues of the rows k1:k1+n-1 of X, packed for the products."
function _trsm_keep!(Bp, R, Y, eX, k1::Int, n::Int, j0::Int, nc::Int, w::_WideIfma{H}, buf) where {H}
    st = Ptr{Int64}(pointer(buf)); F = _IfmaFactor([R], 0); nm = length(w.p)
    GC.@preserve buf Y Bp R for g in 1:cld(nc, 8)
        c0 = 8(g - 1); l1 = min(8, nc - c0)
        ev = _WI(ntuple(l -> (@inline; l <= l1 && (@inbounds eX[c0+l]) != typemin(Int) ? (@inbounds eX[c0+l]) + 1 : 0), Val(8)))
        for k in 1:n; _keep_residues!(F, nothing, _balance(_fixed_eight(l -> (@inline; _el(Y, k1 - 1 + k, j0 + c0 + l)), eltype(Y), l1, ev, Val(H), st)), 1, k, w); end
        @inbounds for m in 1:nm, l in 1:8
            jt, r = fldmod1(c0 + l, 6)
            @simd ivdep for k in 1:n; Bp[r, k1-1+k, jt, m] = R[l, k, m]; end
        end
    end
end
