# Symmetric trailing updates A[i, c] −= Σ_{p∈P} A[i,p] A[c,p] (i ≥ c) with the Ozaki scheme, used by the Cholesky
# factorizations: the slice scheme (`_OzWS`) and the residue scheme (`_CrtWS`), each with its workspace.

"Workspace of the slice scheme (slices F, R, scales e, integer sums G_d)."
struct _OzWS
    β::Int
    NS::Int
    F::Matrix{Float64}
    R::Matrix{Float64}
    e::Vector{Int}
    G::Vector{Matrix{Float64}}
end

function _OzWS(bits::Int, nb::Int, M::Int)
    β, NS = oz_params(bits, nb)
    _OzWS(β, NS, zeros(NS * nb, M), zeros(NS * nb, M), zeros(Int, M), [zeros(M, M) for _ in 1:NS])
end

"""
A[i, c] −= Σ_{p∈P} A[i,p] A[c,p] for i ∈ max(lo, rlo):M, c ∈ lo:lo+w−1, i ≥ c, with slice dgemms.
Rows lo:M are sliced once and their first w columns are reused as the B side.
"""
function _ozaki_syrk!(A::AbstractMatrix{T}, lo::Int, w::Int, P::UnitRange{Int}, ws::_OzWS; rlo::Int=lo) where {T}
    M = size(A, 1); Mr = M - lo + 1; K = length(P); β = ws.β; NS = ws.NS
    rl = max(rlo - lo + 1, 1); rl > Mr && return nothing
    ozaki_slice!(ws.F, ws.R, ws.e, _transpose_block(A, lo:M, P), K, NS, β)
    ozaki_gemms!(ws.G, ws.F, ws.R, K, Mr, w, NS; lower=true)
    e = ws.e; G = ws.G; nt = Threads.nthreads(); c0 = lo - 1
    if w >= 2nt                                   # column j has Mr − j + 1 rows, so deal columns round-robin
        @sync for t in 1:nt
            Threads.@spawn begin
                tmp = _ozaki_tmp(T, β, NS)
                for j in t:nt:w, i in max(j, rl):Mr
                    _ozaki_sub!(A, c0 + i, c0 + j, G, i, j, e[i], e[j], NS, β, tmp)
                end
            end
        end
    else                                          # few columns: split the rows
        _foreach_chunk(rl:Mr) do rows
            tmp = _ozaki_tmp(T, β, NS)
            for j in 1:w, i in max(j, first(rows)):last(rows)
                _ozaki_sub!(A, c0 + i, c0 + j, G, i, j, e[i], e[j], NS, β, tmp)
            end
        end
    end
    nothing
end

"""
Workspace of the residue Cholesky: input residues F[k, i, m], product residues G[i, j, m], column block width wc,
and per-thread scratch reused for the whole factorization. F and G are malloc'ed and released by `_free!`.
"""
struct _CrtWS
    cp::_CrtParams
    F::Array{Float64,3}
    G::Array{Float64,3}
    e::Vector{Int}
    wc::Int
    bits::Int
    tmps::Vector{_CrtTmp}
    rts::Vector{_ResTmp}
end

function _CrtWS(bits::Int, nb::Int, M::Int; wc::Int=128)
    cp = _CrtParams(bits, nb); nm = length(cp.p); nt = Threads.nthreads()
    _CrtWS(cp, _calloc_array(Float64, nb, M, nm), _calloc_array(Float64, M, min(wc, M), nm), zeros(Int, M), min(wc, M), bits,
           [_CrtTmp(cp, bits) for _ in 1:nt], [_ResTmp(cp, nb) for _ in 1:nt])
end

_free!(ws::_CrtWS) = (_free_array!(ws.F); _free_array!(ws.G); nothing)

"""
A[i, c] −= Σ_{p∈P} A[i,p] A[c,p] (i ∈ max(lo, rlo):M, c ∈ lo:lo+w−1, i ≥ c) with the residue scheme, wc columns at a time:
one dgemm per (prime, row block) in Julia tasks, then reconstruction per (column, 64 rows). Each element depends only on
its inputs and scales, so the result does not depend on rlo.
"""
function _ozaki_syrk!(A::AbstractMatrix, lo::Int, w::Int, P::UnitRange{Int}, ws::_CrtWS; rlo::Int=lo)
    M = size(A, 1); Mr = M - lo + 1; cp = ws.cp; nm = length(cp.p)
    rl = max(rlo - lo + 1, 1)
    rl > Mr && return nothing
    c0 = lo - 1
    todo = rl - 1 <= w ? (1:Mr) : [1:w; rl:Mr]               # rows w+1:rl−1 are not updated and not needed
    _gres!(ws.F, ws.e, (i, k) -> _el(A, c0 + i, P[k]), todo, length(P), cp, ws.rts)
    K = length(P); F = ws.F; G = ws.G; e = ws.e
    nt = Threads.nthreads()
    for j0 in 1:ws.wc:w
        j1 = min(j0 + ws.wc - 1, w); nc = j1 - j0 + 1
        i0 = max(j0, rl); nr = Mr - i0 + 1                    # rows i0:Mr (row 1 of G is row i0)
        rbs = collect(Iterators.partition(1:nr, cld(nr, _gemm_split(nm, nt, nr))))
        @sync for m in 1:nm, rb in rbs
            Threads.@spawn BLAS.gemm!('T', 'N', 1.0, view(F, 1:K, i0 - 1 .+ rb, m), view(F, 1:K, j0:j1, m), 0.0, view(G, rb, 1:nc, m))
        end
        njobs = sum(j -> cld(Mr - max(j, rl) + 1, _CRT_RB), j0:j1)
        next = Threads.Atomic{Int}(1)
        @sync for slot in 1:min(nt, njobs)
            Threads.@spawn _crt_recon_worker!(A, G, e, cp, ws.tmps[slot], next, j0, j1, Mr, c0, rl, i0)
        end
    end
    nothing
end
