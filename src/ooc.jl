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
bytes (the lower triangle is overwritten with L). Bit-identical to `chol_lower_ozaki!(A; nb, wc)`.

Each wide panel is as wide as fits in the budget after two panels being read (a multiple of nb; later wide panels have
fewer rows and are wider). The budget does not include the residue workspace. The disk reads are about
M⁴ / (12 × elements of a wide panel).

- `evict`: after use, drop pages from the process only (`:rss`; they stay in the page cache) or also from the page
  cache (`:cache`).
- `private`: while a wide panel is factored, map its columns privately (writes go to anonymous memory) and write them to
  the file once at the end. A shared mapping would have the kernel write the dirty pages back repeatedly while the
  previous panels are subtracted.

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
_ooc_width(budget::Real, rows::Int, elb::Int, nb::Int) = max(nb, (floor(Int, (budget - 2rows * nb * elb) / (rows * elb)) ÷ nb) * nb)

# words of columns c1:c2 in the packed storage (1-based)
_col_words(A::SymPacked, c1::Int, c2::Int) = (A.stride * _pidx(A.M, c1, c1) + 1, A.stride * (_pidx(A.M, A.M, c2) + 1))

"Write back the dirty pages of columns c1:c2 of A on disk (so that they can be dropped from the page cache)."
function _sync_cols!(A::SymPacked, c1::Int, c2::Int)
    spilled(A) || return nothing
    w1, w2 = _col_words(A, c1, c2)
    a, n = _page_span(pointer(A.buf, w1), 8(w2 - w1 + 1))
    ccall(:msync, Cint, (Ptr{Cvoid}, Csize_t, Cint), a, n, 4)        # MS_SYNC
    nothing
end
"Release the pages of columns c1:c2 of A on disk from the process, and with `:cache` from the page cache (clean pages)."
function _drop_cols!(A::SymPacked, c1::Int, c2::Int, evict::Symbol)
    spilled(A) || return nothing
    w1, w2 = _col_words(A, c1, c2)
    a, n = _page_span(pointer(A.buf, w1), 8(w2 - w1 + 1))
    ccall(:madvise, Cint, (Ptr{Cvoid}, Csize_t, Cint), a, n, 4)      # MADV_DONTNEED (shared mapping: contents stay in the file)
    if evict === :cache
        off = Int(a - pointer(A.buf))
        ccall(:posix_fadvise, Cint, (Cint, Int64, Int64, Cint), fd(A.io), off, n, 4)   # POSIX_FADV_DONTNEED
    end
    nothing
end
# byte ranges in the file of rows max(rlo, c):M of the columns c ∈ c1:c2
function _col_segments(A::SymPacked, c1::Int, c2::Int, rlo::Int)
    st = 8A.stride; M = A.M
    [(st * _pidx(M, max(rlo, c), c), st * (M - max(rlo, c) + 1)) for c in c1:c2]
end
const _OOC_GAP = 128 * 1024
"Read rows rlo:M of columns c1:c2 of A on disk in order with pread into the page cache (the data are discarded; gaps up to 128 KB are read through)."
function _read_cols!(scratch::Vector{UInt8}, A::SymPacked, c1::Int, c2::Int, rlo::Int)
    spilled(A) || return nothing
    segs = _col_segments(A, c1, c2, rlo)
    off, len = segs[1]
    for (o, l) in Iterators.drop(segs, 1)
        if o - (off + len) <= _OOC_GAP
            len = o + l - off
        else
            _pread_discard!(scratch, A, off, len); off, len = o, l
        end
    end
    _pread_discard!(scratch, A, off, len)
end
function _pread_discard!(scratch::Vector{UInt8}, A::SymPacked, off::Int, len::Int)
    cs = length(scratch); done = 0
    GC.@preserve scratch while done < len
        n = min(cs, len - done)
        _pread_all!(fd(A.io), pointer(scratch), n, off + done)
        done += n
    end
end
# the pages covering [p, p+n) (the end pages may be shared with neighboring columns; dropping them keeps the contents)
function _page_span(p::Ptr, n::Int)
    ps = 4096; a = UInt(p) & ~UInt(ps - 1)
    (Ptr{Cvoid}(a), Int(cld(UInt(p) + n - a, ps) * ps))
end

# Private mapping of a wide panel: remap part [a, a+n) of the file mapping with MAP_FIXED (buf keeps its address; buf
# maps the file from offset 0).
const _PROT_RW = Cint(3); const _MAP_SHARED = Cint(0x01); const _MAP_PRIVATE = Cint(0x02); const _MAP_FIXED = Cint(0x10)
function _remap!(A::SymPacked, a::Ptr{Cvoid}, n::Int, flags::Cint)
    off = Int(UInt(a) - UInt(pointer(A.buf)))
    r = ccall(:mmap, Ptr{Cvoid}, (Ptr{Cvoid}, Csize_t, Cint, Cint, Cint, Int64), a, n, _PROT_RW, flags | _MAP_FIXED, fd(A.io), off)
    r == a || error("mmap (MAP_FIXED) failed: ", Libc.strerror(Libc.errno()))
    nothing
end
"""
Map the pages lying entirely inside columns c1:c2 of A on disk privately (reads see the current page cache, writes go
to anonymous memory). The two end pages, which may be shared with neighboring columns, stay shared: dropping a
private page with MADV_DONTNEED would lose what was written to it.
"""
function _privatize_cols!(A::SymPacked, c1::Int, c2::Int)
    spilled(A) || return nothing
    w1, w2 = _col_words(A, c1, c2)
    ps = UInt(4096)
    lo = (UInt(pointer(A.buf, w1)) + ps - 1) & ~(ps - 1)              # round inwards
    hi = (UInt(pointer(A.buf, w2)) + 8) & ~(ps - 1)
    hi <= lo && return nothing
    a, n = Ptr{Cvoid}(lo), Int(hi - lo)
    _remap!(A, a, n, _MAP_PRIVATE)
    (a, n)
end
"Write the privately mapped pages to the file with pwrite (through the `bounce` buffer) and map them shared again."
function _publish_cols!(A::SymPacked, span, bounce::Vector{UInt8})
    span === nothing && return nothing
    a, n = span
    off = Int(UInt(a) - UInt(pointer(A.buf)))
    cs = length(bounce); done = 0
    GC.@preserve A bounce while done < n
        k = min(cs, n - done)
        unsafe_copyto!(pointer(bounce), Ptr{UInt8}(a) + done, k)
        _pwrite_all!(fd(A.io), pointer(bounce), k, off + done)
        done += k
    end
    _remap!(A, a, n, _MAP_SHARED)
    nothing
end
function _pwrite_all!(fd, p::Ptr{UInt8}, len::Int, off::Int)
    done = 0
    while done < len
        r = ccall(:pwrite, Cssize_t, (Cint, Ptr{UInt8}, Csize_t, Int64), fd, p + done, min(len - done, 1 << 30), off + done)
        r > 0 || error("pwrite failed (", r < 0 ? Libc.strerror(Libc.errno()) : "0 bytes", ")")
        done += r
    end
    nothing
end
