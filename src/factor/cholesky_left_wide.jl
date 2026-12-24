# Left-looking residue Cholesky (`chol_lower_crt_left!`, dgemm products) with the work on the numbers done eight rows at a
# time (src/wide/fixed.jl). A panel is copied into digits of base 2^52; each of its sub-panels goes through reconstruction,
# triangular solve and residues in one pass over the rows, and the finished panel is copied back. The products of residues
# and the stored residues of L are those of the dgemm path.

"Digits (`WideFloat{D}`) used inside for numbers of `bits` bits: few sizes, so that they can be compiled with the package."
const _WIDE_SIZES = (6, 8, 11, 16, 21)
const _WIDE_MIN = Ref(96)           # smallest matrix for this path
_wide_size(bits::Int) = findfirst(D -> WideFloats.BITS * (D - 1) + 1 >= bits, _WIDE_SIZES)
# Float64x2 is as fast with its own arithmetic
const _WideElem = Union{BigFloat,WideFloat,MultiFloat{Float64,3},MultiFloat{Float64,4}}
_wide_chol(A, bits::Int, M::Int, done::Int) = _WIDE[] && eltype(A) <: _WideElem && done == 0 && M >= _WIDE_MIN[] && _wide_size(bits) !== nothing

"Whether `chol_lower_crt_left!` takes this path by default for an n × n matrix like A."
_wide_default(A, n::Int=size(A, 1)) = !has_ifma() && !has_sme() && _wide_chol(A, _nbits(A), n, 0)

"Triangle of a sub-panel in the form the rows below need: digits of L[c, p]·2^{-e_c} and of 2^{e_c}/L[c, c]·2^{-52q_c}."
struct _WideTriangle{D}
    L::Array{Float64,3}
    R::Matrix{Float64}
    q::Vector{Int}
end
_WideTriangle{D}(w::Int) where {D} = _WideTriangle{D}(zeros(D, w, w), zeros(D + 1, w), zeros(Int, w))

"Digits 0..H of one number x·2^{-e}, |x| < 2^{e-1}, balanced."
@inline _fixed_digits(x::WideFloat, e::Int, h::Val) = map(v -> v[1], _balance((_WI(0), _to_fixed(WideFloats.WideVec(x).c, _WI(e), h)...)))

"""
Factor rows and columns s1:s2 of the panel P one number at a time (with one digit more than D) and fill `tr`. G holds the
residues of the sums over the earlier columns (`recon`). Later columns use the rounded numbers. Returns 0, or the column whose pivot is
not positive, with that pivot in P.
"""
function _wide_triangle!(tr::_WideTriangle{D}, P::_WidePanel{D}, G, s1::Int, s2::Int, ev, recon::Bool, wc::_WideCrt{D}, buf) where {D}
    w = s2 - s1 + 1; E = D + 1; T = WideFloat{E}; X = Matrix{T}(undef, w, w); more(x) = T(WideFloats.resize(x.c, Val(E)))
    st = 8 * size(G, 1) * size(G, 2)
    GC.@preserve P G ev wc buf for c in s1:s2, g in (c-1)>>3+1:(s2-1)>>3+1
        e = vload(_WI, pointer(ev, 8g - 7)) + ev[c]
        t = _to_fixed(_wload(P, g, c), e, Val(D))
        recon && (t = _sub_reconstructed(t, pointer(G, 8g - 7 + size(G, 1) * (c - 1)), st, wc, pointer(buf)))
        x = _from_fixed(_balance(t), e, Val(E))
        for l in 1:8; i = 8(g - 1) + l; c <= i <= s2 && (X[i-s1+1, c-s1+1] = T(WideFloats.lane(x, l))); end
    end
    for c in 1:w
        for p in 1:c-1, i in c:w; X[i, c] -= X[i, p] * X[c, p]; end
        X[c, c] > 0 || (P[s1+c-1, s1+c-1] = WideFloat{D}(X[c, c]); return s1 + c - 1)
        ec = ev[s1+c-1]; r = WideFloat{D}(sqrt(X[c, c])); P[s1+c-1, s1+c-1] = r; X[c, c] = more(r); v = inv(X[c, c])
        for i in c+1:w
            y = WideFloat{D}(X[i, c] * v); P[s1+i-1, s1+c-1] = y; X[i, c] = more(y)
            tr.L[:, c, i] .= Base.tail(_fixed_digits(y, ev[s1+i-1], Val(D)))
        end
        q = max(0, fld(exponent(v) + ec + 2, 52)); tr.q[c] = q                       # 2^{e_c} v 2^{-52q} < 2^51
        tr.R[:, c] .= _fixed_digits(WideFloat{D}(v), 52 + 52q - ec, Val(D))
    end
    0
end

_wide_scratch(D::Int, nm::Int, sw::Int) = zeros(8 * (nm * sw + D * sw + nm + 2))

"""
Sub-panel s1:s2 of the rows 8g-7:8g, g ∈ gs, below the triangle `tr`: subtract the reconstructed sums and the products of
this sub-panel, divide by the diagonal, store, and write the residues Fp[k, i, m] unless Fp is nothing.
"""
function _wide_rows!(P::_WidePanel{D}, G, Fp, gs, s1::Int, s2::Int, ev, recon::Bool, tr::_WideTriangle{D}, wc::_WideCrt{D}, buf) where {D}
    w = s2 - s1 + 1; nm = length(wc.p); ld = size(G, 1); st = 8 * ld * size(G, 2)
    pb = pointer(buf); sb = 64nm; px = pb + sb * w; pz = px + 64D * w                # residues [8, m, k], digits [8, h, k], scratch
    X(p) = ntuple(h -> (@inline; vload(_WF, px + 64 * (h - 1 + D * (p - 1)))), Val(D))
    zero_ = ntuple(_ -> _WI(0), Val(D + 1))
    GC.@preserve P G Fp ev tr wc buf for g in gs
        e = vload(_WI, pointer(ev, 8g - 7))
        for c in 1:w
            j = s1 + c - 1
            t = _to_fixed(_wload(P, g, j), e + ev[j], Val(D))
            recon && (t = _sub_reconstructed(t, pointer(G, 8g - 7 + ld * (j - 1)), st, wc, pz))
            for p in 1:c-1; t = _addmul(t, X(p), pointer(tr.L) + 8D * (p - 1 + size(tr.L, 2) * (c - 1)), Val(D), Val(-1)); end
            y = _balance(_addmul(zero_, _balance(t), pointer(tr.R) + 8(D + 1) * (c - 1), Val(D + 1), Val(1)))
            q = tr.q[c]
            v = _from_fixed(q > 0 ? ntuple(k -> k > q ? y[k-q] : _WF(0.0), Val(D)) : y, e, Val(D))
            _wstore!(P, v, g, j)
            x = _balance(_to_fixed(v, e, Val(D)))                                    # as stored: later columns see its rounding
            ntuple(h -> (@inline; vstore(x[h], px + 64 * (h - 1 + D * (c - 1))); nothing), Val(D))
            Fp === nothing || _fixed_residues!(pb + sb * (c - 1), x, wc)
        end
        Fp === nothing || _wide_put_residues!(Fp, pb, sb, w, nm, s1, 8(g - 1))
    end
    nothing
end
@inline function _wide_put_residues!(Fp, pb, sb, w, nm, s1, i0)
    ld = size(Fp, 1); GC.@preserve Fp for m in 1:nm
        dst = pointer(Fp, s1 + ld * (i0 + size(Fp, 2) * (m - 1))); src = pb + 64(m - 1); k = 0
        while k + 8 <= w; _transpose8!(dst + 8k, 8ld, src + sb * k, sb); k += 8; end
        for c in k+1:w, l in 1:8; unsafe_store!(dst + 8ld * (l - 1), unsafe_load(src + sb * (c - 1), l), c); end
    end
    nothing
end

"f(slot, range) on the threads, taking `chunk` items of r at a time."
function _wide_parallel(f::F, r::UnitRange{Int}, chunk::Int) where {F}
    isempty(r) && return nothing
    n = min(Threads.nthreads(), cld(length(r), chunk))
    n == 1 && return f(1, r)
    next = Threads.Atomic{Int}(first(r))
    @sync for slot in 1:n
        Threads.@spawn while true
            a = Threads.atomic_add!(next, chunk)
            a > last(r) && break
            f(slot, a:min(a + chunk - 1, last(r)))
        end
    end
    nothing
end

function _wide_copy_in!(P::_WidePanel, A, j1::Int, j2::Int)
    last = size(A, 1) - j1 + 1; ng = size(P.d, 3)
    GC.@preserve A _wide_parallel(1:cld(ng, 8), 1) do _, r
        for b in r, c in 1:j2-j1+1, g in max(8b - 7, (c - 1) >> 3 + 1):min(8b, ng); _wide_read!(P, A, j1 - 1, g, c, j1 + c - 1, last); end
    end
end
function _wide_copy_out!(A, P::_WidePanel, j1::Int, j2::Int)
    last = size(A, 1) - j1 + 1; ng = size(P.d, 3)
    GC.@preserve A _wide_parallel(1:cld(ng, 8), 1) do _, r
        for b in r, c in 1:j2-j1+1, g in max(8b - 7, (c - 1) >> 3 + 1):min(8b, ng); _wide_write!(A, P, j1 - 1, g, c, j1 + c - 1, c, last); end
    end
end

"""
Factor the lower triangle of A; eL: `_diag_scales!`. Returns 0, or the first column whose pivot is not positive. A then has that pivot
on its diagonal and is overwritten up to the panel before, or with `keep` it is unchanged.
"""
_chol_left_wide!(A, eL, bits::Int, nb::Int; times=nothing, keep::Bool=false) =
    _chol_left_wide!(A, eL, bits, nb, Val(_WIDE_SIZES[_wide_size(bits)]), times, keep)
function _chol_left_wide!(A, eL, bits::Int, nb::Int, ::Val{D}, times, keep::Bool) where {D}
    done = _WidePanel{D}[]
    M = size(A, 1); Mp = 8cld(M, 8); nb = 8cld(min(nb, 96), 8); sw = 16; nt = Threads.nthreads()
    cp = _crt_params(bits, max(Mp, _WIDE_MIN[])); nm = length(cp.p); wc = _WideCrt{D}(cp)
    bk = _LeftDgemm(cp, _calloc_array(Float64, Mp, nb, nm), Array{Float64,3}[], Int[], _CrtTmp[], _ResTmp[])
    bufs = [_wide_scratch(D, nm, sw) for _ in 1:nt]; tr = _WideTriangle{D}(sw); ev = zeros(Int, Mp)
    panels = [(j, min(j + nb - 1, M)) for j in 1:nb:M]
    try
        _with_blas_threads(1) do
            for (b, (j1, j2)) in enumerate(panels)
                w = j2 - j1 + 1; Mr = Mp - j1 + 1; ng = Mr >> 3
                copyto!(fill!(ev, 0), 1, eL, j1, M - j1 + 1)
                P = _WidePanel{D}(ng, w)
                _timed(times, :copy) do; _wide_copy_in!(P, A, j1, j2); end
                b > 1 && _timed(times, :products) do; _left_products!(bk, b, j1, w, Mr, panels); end
                Fp = _calloc_array(Float64, w, Mr, nm); push!(bk.F, Fp); push!(bk.F0, j1 - 1)
                for s1 in 1:sw:w
                    s2 = min(s1 + sw - 1, w); recon = j1 + s1 > 2
                    s1 > 1 && _timed(times, :products_panel) do; _left_products_panel!(bk, Fp, s1, s2, Mr, b > 1); end
                    bad = _timed(() -> _wide_triangle!(tr, P, bk.G, s1, s2, ev, recon, wc, bufs[1]), times, :panel)
                    if bad > 0                              # leave the pivot on the diagonal (`_chol_info`)
                        keep || GC.@preserve A _wide_set!(A, j1 + bad - 1, j1 + bad - 1, P[bad, bad])
                        return j1 + bad - 1
                    end
                    _timed(times, :rows) do
                        _wide_parallel((s2-1)>>3+2:ng, 4) do slot, gs
                            j1 + s2 - 1 == M ? _wide_rows!(P, bk.G, nothing, gs, s1, s2, ev, recon, tr, wc, bufs[slot]) :
                                               _wide_rows!(P, bk.G, Fp, gs, s1, s2, ev, recon, tr, wc, bufs[slot])
                        end
                    end
                end
                keep ? push!(done, P) : _timed(times, :copy) do; _wide_copy_out!(A, P, j1, j2); end
            end
            _timed(times, :copy) do; for (b, P) in enumerate(done); _wide_copy_out!(A, P, panels[b]...); end; end
            0
        end
    finally
        _free!(bk)
    end
end

"""
Cholesky of the lower triangle of a matrix of WideFloat numbers in place: 0, or the column whose pivot is not positive (A unchanged);
`nothing` if this path does not apply.
"""
function _wide_direct!(A::AbstractMatrix{<:WideFloat}; nb::Int=256, ifma::Bool=has_ifma(), sme::Bool=has_sme(), done::Int=0, times=nothing, kw...)
    M = LinearAlgebra.checksquare(A); eL = Vector{Int}(undef, M)
    !ifma && !sme && _wide_chol(A, _nbits(A), M, done) && _lower_code(A) == 0 && _diag_scales!(eL, A) || return nothing
    _chol_left_wide!(A, eL, _nbits(A), max(1, min(nb, M)); times, keep=true)
end
