# Out-of-core Cholesky of a SymPacked on disk. The right-looking `chol_lower_ozaki!` updates the whole trailing matrix
# after every panel, so a factor that does not fit in RAM would be read again for every panel. Here the columns are
# split into wide panels (width W, a multiple of nb), and for each wide panel
#   (1) the contributions of the previous nb-panels k = 1, 2, … are subtracted in order (left-looking), and
#   (2) the wide panel is factored right-looking.
# Every element receives the contributions of the panels k in increasing order, each as one exact sum rounded once,
# so the result is bit-identical to `chol_lower_ozaki!` with the same nb and wc. Only the wide panel (rows s1:M × W),
# one previous panel and the workspace are in RAM; the previous panels are read again for each wide panel.

"""
    chol_lower_ozaki_ooc!(A::SymPacked; budget, nb=256, wc=128, leaf=16, ozmin=16, evict=:cache, private=true) -> Bool

Cholesky factorization of a `SymPacked` on disk (`spill!`, `SymPacked(M; dir)`) within a RAM budget of `budget`
bytes (the lower triangle is overwritten with L). Bit-identical to `chol_lower_ozaki!(A; nb, wc, leaf, ozmin)` with the
same four values.

Each wide panel is as wide as fits in the budget after two panels being read (a multiple of nb; later wide panels have
fewer rows and are wider). The budget does not include the residue workspace. The disk reads are about
M⁴ / (12 × elements of a wide panel).

- `evict`: after use, drop pages from the process only (`:rss`; they stay in the page cache) or also from the page
  cache (`:cache`).
- `private`: while a wide panel is factored, map its columns privately (writes go to anonymous memory) and write them to
  the file once at the end. A shared mapping would have the kernel write the dirty pages back repeatedly while the
  previous panels are subtracted.

NaN or ±Inf in the lower triangle: false; a finite element with an exponent beyond ±2^40: an ArgumentError. Each wide
panel is checked as it is read, so A is then overwritten with the factor up to the wide panel before it, as when false
is returned for a matrix that is not positive definite (before 12-12 18:00 the whole matrix was read once more first).

It also works on a matrix in RAM (without benefit).
"""
function chol_lower_ozaki_ooc!(A::SymPacked; budget::Real, nb::Int=256, wc::Int=128, leaf::Int=16, ozmin::Int=16,
                               evict::Symbol=:cache, private::Bool=true)
    evict in (:rss, :cache) || throw(ArgumentError("evict must be :rss or :cache"))
    M = A.M; elb = 8A.stride
    nb = max(1, min(nb, M))
    ws = _CrtWS(A.prec, nb, M; wc=wc)
    scratch = [Vector{UInt8}(undef, spilled(A) ? 1 << 26 : 0) for _ in 1:2]    # discarded reads (double buffer)
    try
        _with_blas_threads(1) do
            s1 = 1
            while s1 <= M
                W = _ooc_width(budget, M - s1 + 1, elb, nb)
                s2 = min(s1 + W - 1, M); w = s2 - s1 + 1
                span = private ? _privatize_cols!(A, s1, s2) : nothing
                # (1) contributions of the previous panels (left-looking)
                _read_cols!(scratch[1], A, s1, s2, s1)
                # NaN, ±Inf (the residue products would read them as 0, review 2026-12-12) and exponents beyond ±2^40,
                # checked as each wide panel is read: no extra pass over the disk (review 12-12 afternoon R2)
                c = _lower_code(A, s1, s1, s2)
                if c != 0
                    _publish_cols!(A, span, scratch[1])
                    c == 1 && return false
                    throw(ArgumentError("an element has a BigFloat exponent beyond ±2^40, which the residue products cannot hold"))
                end
                # rows s1:M of panel k are read in order by one task while the previous panel is being used
                panels = [(k1, min(k1 + nb - 1, s1 - 1)) for k1 in 1:nb:s1-1]
                rd = isempty(panels) ? nothing : Threads.@spawn _read_cols!(scratch[1], A, panels[1]..., s1)
                for (q, (k1, k2)) in enumerate(panels)
                    fetch(rd)
                    rd = q < length(panels) ? Threads.@spawn(_read_cols!(scratch[mod1(q + 1, 2)], A, panels[q+1]..., s1)) : nothing
                    _ozaki_syrk!(A, s1, w, k1:k2, ws)
                    _drop_cols!(A, k1, k2, evict)                  # read again for the next wide panel
                end
                # (2) the wide panel, right-looking
                for k1 in s1:nb:s2
                    k2 = min(k1 + nb - 1, s2)
                    ok = _chol_panel!(A, k1, k2, M; leaf, ws, ozmin)
                    ok || (_publish_cols!(A, span, scratch[1]); return false)
                    k2 < s2 && _ozaki_syrk!(A, k2 + 1, s2 - k2, k1:k2, ws)
                end
                _publish_cols!(A, span, scratch[1])
                evict === :cache && _sync_cols!(A, s1, s2)         # with :rss the kernel writes the dirty pages later
                _drop_cols!(A, s1, s2, evict)
                s1 = s2 + 1
            end
            true
        end
    finally
        _free!(ws)
    end
end

"Width of a wide panel with `rows` rows: the budget minus two panels being read (rows × nb each), a multiple of nb ≥ nb."
# (the quotient is capped before `floor`: `budget=Inf` or > 1e22 threw InexactError, review 2026-12-12 #7)
_ooc_width(budget::Real, rows::Int, elb::Int, nb::Int) =
    max(nb, (floor(Int, min((budget - 2rows * nb * elb) / (rows * elb), typemax(Int) ÷ 4)) ÷ nb) * nb)

# `WidePacked`: factored in its BigFloat storage
for f in (:chol_lower!, :chol_lower_persist!, :chol_lower_ozaki!, :chol_lower_crt_left!, :chol_lower_ozaki_ooc!)
    @eval $f(A::WidePacked; kw...) = _at_prec(() -> $f(A.P; kw...), A.P)
end
trsm_lower_ozaki!(Y::StridedMatrix{WideFloat{D}}, L::WidePacked{D}; kw...) where {D} = trsm_lower_ozaki!(Y, Matrix(L); kw...)
