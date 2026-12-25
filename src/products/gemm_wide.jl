# `gemm_ozaki!` with dgemm products: residues of A and B and the reconstruction of C eight numbers at a time on the digits of
# WideFloats.jl (src/wide/fixed.jl).

"Whether the `:blas` backend of `gemm_ozaki!` uses this path where it applies (switch for comparisons and tests)."
const _WIDE_GEMM = Ref(true)

"The matrix whose rows of residues are the rows of A, or the columns of A after column j0."
struct _WideRows{X}; A::X; _WideRows(A::AbstractMatrix) = new{typeof(A)}(A); end      # (the default constructor is ambiguous with MultiFloats')
struct _WideCols{X}; A::X; j0::Int; end
@inline _at(r::_WideRows, i, k) = _el(r.A, i, k)
@inline _at(r::_WideCols, i, k) = _el(r.A, k, r.j0 + i)

"F[k, i, m] = round(x(i, k)·2^{B - e[i]}) mod p_m (symmetric) for i in 1:M and k in 1:K; F has a multiple of eight rows i."
function _wide_gres!(F, e, x, M::Int, K::Int, wc::_WideCrt{D}, bufs) where {D}
    T = eltype(x.A); nm = length(wc.p); W = 16; sb = 64nm; el = _el_bytes(_at(x, 1, 1)); ahead = x isa _WideRows ? 4 : 8
    X = x.A
    GC.@preserve X _wide_parallel(1:cld(M, 8), max(1, 512 ÷ K)) do slot, gs
        buf = bufs[slot]
        GC.@preserve buf wc for g in gs
            i0 = 8(g - 1); n = min(8, M - i0); pb = pointer(buf); st = Ptr{Int64}(pb + sb * W)
            ev = _WI(ntuple(l -> (@inline; l <= n && (@inbounds e[i0+l]) != typemin(Int) ? (@inbounds e[i0+l]) + 1 : 0), Val(8)))
            for k0 in 0:W:K-1
                w = min(W, K - k0)
                for c in 1:w
                    k = k0 + c
                    el > 0 && k + ahead <= K && for l in 1:n; _prefetch_el(_at(x, i0 + l, k + ahead), el); end
                    y = _balance(_fixed_eight(l -> (@inline; _at(x, i0 + l, k)), T, n, ev, Val(D), st))
                    _fixed_residues!(pb + sb * (c - 1), y, wc)
                end
                _wide_put_residues!(F, pb, sb, w, nm, k0 + 1, i0)
            end
        end
    end
    nothing
end

"C[:, j0 + j] ∓ Z[:, j]·2^{eA + eB[j] - 2B} (or as `_CRT_FROM` asks), Z given by its residues G[i, j, m]."
function _wide_grecon!(C, G, eA, eB, j0::Int, nc::Int, neg::Bool, head::Int, wc::_WideCrt{D}, bufs, from) where {D}
    M = size(C, 1); ld = size(G, 1); st = 8 * ld * size(G, 2); ng = cld(M, 8); nb = cld(ng, 8)      # tiles of 64 rows
    GC.@preserve C from _wide_parallel(1:nb*nc, 4) do slot, r
        buf = bufs[slot]; zero_ = ntuple(_ -> _WI(0), Val(D + 1))
        GC.@preserve buf wc G for q in r
            j, b = divrem(q - 1, nb) .+ 1; eb = @inbounds eB[j]
            for g in 8b-7:min(8b, ng)
                i0 = 8(g - 1); n = min(8, M - i0); has = l -> l <= n && (@inbounds eA[i0+l]) != typemin(Int) && eb != typemin(Int)
                ev = _WI(ntuple(l -> (@inline; has(l) ? (@inbounds eA[i0+l]) + eb + head : 0), Val(8)))
                t = _sub_reconstructed(zero_, pointer(G, i0 + 1 + ld * (j - 1)), st, wc, pointer(buf))         # -Z
                x = _from_fixed(_balance(t), ev, Val(D))
                y = neg ? x : WideFloats.negcore(x)
                _wide_combine!(C, from, i0, n, j0 + j, y)
            end
        end
    end
    nothing
end
@inline _wide_combine!(C, ::Nothing, i0, n, j, y::_WCore8{D}) where {D} = _wide_put_eight!(C, i0, n, j, WideFloats.add(_wide_eight(Val(D), C, i0, n, j), y))
@inline _wide_combine!(C, ::Integer, i0, n, j, y) = _wide_put_eight!(C, i0, n, j, y)
@inline _wide_combine!(C, X::AbstractMatrix, i0, n, j, y::_WCore8{D}) where {D} = _wide_put_eight!(C, i0, n, j, WideFloats.add(_wide_eight(Val(D), X, i0, n, j), y))

"Whether the dgemm path of `gemm_ozaki!` goes through `_gemm_ozaki_wide!`."
_wide_gemm(C, bits::Int) = _WIDE_GEMM[] && eltype(C) <: _WideElem && _wide_size(bits) !== nothing

_gemm_ozaki_wide!(C, A, B, sub::Bool, wc::Int, times) = _gemm_ozaki_wide!(C, A, B, sub, wc, times, Val(_WIDE_SIZES[_wide_size(_nbits(C))]))
function _gemm_ozaki_wide!(C, A, B, sub::Bool, wc::Int, times, ::Val{D}) where {D}
    M, K = size(A); N = size(B, 2); nt = Threads.nthreads(); from = _CRT_FROM[]
    Kp = max(K, 128)                                             # primes below 2^24 (`_WideCrt`)
    cp, offA, offB = _crt_offsets(_input_bits(A, B, _nbits(C), K), Kp); nm = length(cp.p)
    # inputs with few bits have raised scales (offA, offB) and Z is that much smaller: the columns start at its leading digits
    head = 2 + ndigits(K; base=2) - offA - offB; w = _wide_crt(Val(D), cp, 1, head)
    wc = min(8cld(wc, 8), 8cld(N, 8)); Mp = 8cld(M, 8); bufs = [zeros(8 * (nm * 16 + D + 3)) for _ in 1:nt]
    eA = zeros(Int, M); eB = zeros(Int, wc)
    _with_work(_work_size(K, Mp, nm) + _work_size(K, wc, nm) + _work_size(Mp, wc, nm)) do work
        o = Ref(0); FA = _take!(work, o, Float64, K, Mp, nm); FB = _take!(work, o, Float64, K, wc, nm); G = _take!(work, o, Float64, Mp, wc, nm)
        _with_blas_threads(1) do
            _timed(times, :residues) do
                GC.@preserve A _row_scales!(eA, (i, k) -> _el(A, i, k), 1:M, K, offA)
                _wide_gres!(FA, eA, _WideRows(A), M, K, w, bufs)
            end
            rbs = collect(Iterators.partition(1:Mp, 8cld(Mp, 8 * _gemm_split(nm, nt, Mp))))
            for j0 in 0:wc:N-1
                nc = min(wc, N - j0)
                _timed(times, :residues) do
                    GC.@preserve B _row_scales!(eB, (j, k) -> _el(B, k, j0 + j), 1:nc, K, offB)
                    _wide_gres!(FB, eB, _WideCols(B, j0), nc, K, w, bufs)
                end
                _timed(times, :products) do
                    @sync for m in 1:nm, rb in rbs
                        Threads.@spawn _residue_gemm!(view(G, rb, 1:nc, m), view(FA, :, rb, m), view(FB, :, 1:nc, m))
                    end
                end
                _timed(times, :reconstruction) do; _wide_grecon!(C, G, eA, eB, j0, nc, sub, head, w, bufs, from); end
            end
        end
    end
    C
end

# WideFloat matrices as they are (`_nt_gemm!`, which has checked that A and B are finite); false: not taken here
function _wide_mul_direct!(C::AbstractMatrix{T}, A::AbstractMatrix{T}, B::AbstractMatrix{T}, sub::Bool; wc::Int=256, backend::Symbol=:auto, times=nothing) where {T<:WideFloat}
    backend === :auto && (backend = _auto_backend())
    wc > 0 && backend === :ifma && _ifma_ok() && _wide_ifma_gemm(C, A, B, size(A, 2)) && (_ifma_call(_gemm_wide_ifma!, C, A, B, sub, wc, times); return true)
    wc > 0 && backend === :blas && _wide_gemm(C, _nbits(C)) || return false
    _gemm_ozaki_wide!(C, A, B, sub, wc, times)
    true
end
