# Left-looking Cholesky with IFMA products and the numbers in digits of base 2^52: as `_chol_left_wide!`, with the residues of wide/ifma.jl.

"As `_chol_left_wide!`, with IFMA products."
function _chol_left_wide_ifma!(A, eL, bits::Int, nb::Int, times)
    D = _WIDE_SIZES[_wide_size(bits)]; _chol_left_wide_ifma!(A, eL, nb, _wide_ifma(Val(D), max(size(A, 1), _WIDE_MIN[])), times)
end
function _chol_left_wide_ifma!(A, eL, nb::Int, wc::_WideIfma{D}, times) where {D}
    M = size(A, 1); nm = length(wc.p); nb = 16cld(min(nb, _WIFMA_NB[]), 16); T = cld(M, 16)
    n = 2_work_size(M + _IF_PAD + _IF_GOFF, nb + 8, nm) + sum(t -> _work_size(16, 16t, nm), 1:T) + nm * _work_size(6 * M * cld(nb, 6)) + _panel_size(Val(D), cld(M, 8), nb)
    _with_work(w -> _with_blas_threads(() -> _chol_left_wide_ifma!(A, eL, nb, wc, w, times), 1), n)
end
function _chol_left_wide_ifma!(A, eL, nb::Int, wc::_WideIfma{D}, work::Vector{Float64}, times) where {D}
    M = size(A, 1); Mp = 8cld(M, 8); nm = length(wc.p); sw = _WIFMA_SW[]; o = Ref(0); km = _IFMA_KMAX[]; T = cld(M, 16)
    lo, hi = (_take!(work, o, UInt64, M + _IF_PAD + _IF_GOFF, nb + 8, nm) for _ in 1:2)
    op = o[]; o[] += _panel_size(Val(D), Mp >> 3, nb)
    bk = _LeftIfma(wc.cp, lo, hi, [_take!(work, o, UInt64, 16, 16t, nm) for t in 1:T], [_take!(work, o, UInt64, 6 * M * cld(nb, 6)) for _ in 1:nm], _IfmaTmp[])
    G = _IfmaSums(lo, hi, _IF_GOFF); bufs = [_wide_scratch(D, nm, sw) for _ in 1:Threads.nthreads()]; tr = _WideTriangle{D}(sw); ev = zeros(Int, Mp)
    for j1 in 1:nb:M
        j2 = min(j1 + nb - 1, M); w = j2 - j1 + 1; ng = (Mp - j1 + 1) >> 3; F = _IfmaFactor(bk.LT, j1 - 1)
        copyto!(fill!(ev, 0), 1, eL, j1, M - j1 + 1)
        P = _work_panel(Val(D), work, Ref(op), ng, w)
        _timed(times, :copy) do; _wide_copy_in!(P, A, j1, j2); end
        j1 > 1 && _timed(times, :products) do
            _ifma_prod!(bk, 1, j1 - 1, j1, j2, j1, M, j1, false)
            _ifma_nterms(j1 - 1, km) + nb > km && _ifma_norm_region!(bk, j1, M, j1, j2, j1)
        end
        for s1 in 1:sw:w
            s2 = min(s1 + sw - 1, w); recon = j1 + s1 > 2
            s1 > 1 && _timed(times, :products_panel) do; _ifma_prod!(bk, j1, j1 + s1 - 2, j1 + s1 - 1, j1 + s2 - 1, j1 + s1 - 1, M, j1, j1 > 1); end
            bad = _timed(() -> _wide_triangle!(tr, P, G, s1, s2, ev, recon, wc, bufs[1]), times, :panel)
            if bad > 0
                GC.@preserve A _wide_set!(A, j1 + bad - 1, j1 + bad - 1, P[bad, bad])
                return j1 + bad - 1
            end
            _timed(times, :rows) do
                _wide_parallel((s2-1)>>3+2:ng, 4) do slot, gs
                    j1 + s2 - 1 == M ? _wide_rows!(P, G, nothing, gs, s1, s2, ev, recon, tr, wc, bufs[slot]) :
                                       _wide_rows!(P, G, F, gs, s1, s2, ev, recon, tr, wc, bufs[slot])
                end
            end
        end
        _timed(times, :copy) do; _wide_copy_out!(A, P, j1, j2); end
    end
    0
end
const _WIFMA_NB = Ref(96)            # panel, a multiple of 16
const _WIFMA_SW = Ref(16)            # sub-panel, a multiple of 8
