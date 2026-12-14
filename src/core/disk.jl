# Matrices on disk (`spill!`, `SymPacked(M; dir)`). The storage of a SymPacked is a memory-mapped file that is
# deleted right after it is created, so the space is returned when the array is collected or the process exits. The
# type and the values are unchanged, so all routines accept it. The pages go through the OS page cache: with enough
# free memory they stay in RAM; otherwise they are reclaimed and read again. With `evict = true`, the pages are also
# dropped from the page cache after every full pass over the matrix (`_after_pass!`).
#
# Also here: column-range I/O (used by the out-of-core Cholesky) and read-ahead. When many threads fault in pages of
# different columns, a hard disk seeks between them; instead one reader reads the column blocks with pread in the
# order in which the computation uses them, and the computation waits for its block (`_prefetch`, `_await`).

"""
    spill!(P::SymPacked, dir; evict=false) -> P

Move the storage of P to a file in `dir` and release the RAM (the values are unchanged). The pages are released from
the process after writing; touching them brings them back from the page cache or the disk. With `evict = true` the
pages are also dropped from the page cache after every pass over the matrix. The file is deleted at once.
"""
function spill!(P::SymPacked, dir::AbstractString; evict::Bool=false)
    spilled(P) && (P.evict = evict; return P)
    m, io = _mmap_buf(dir, length(P.buf))
    copyto!(m, P.buf)
    P.buf = m; P.io = io; P.spilled = true; P.evict = evict
    evict ? evict!(P) : release_pages!(P)
    GC.gc()                                   # collect the old storage (old generations are not freed by young collections)
    P
end

"""
    release_pages!(P::SymPacked) -> P

Release the pages of a `SymPacked` on disk from the resident memory of the process (dirty pages are written back by
the kernel later). The pages stay in the page cache (see `evict!`). Does nothing for a matrix in RAM.
macOS: no effect (MADV_DONTNEED only deactivates the pages of a file mapping; measured 2026-12-12).
"""
function release_pages!(P::SymPacked)
    spilled(P) || return P
    Mmap.madvise!(P.buf, Mmap.MADV_DONTNEED)
    P
end

"""
    evict!(P::SymPacked) -> P

Write back the pages of a `SymPacked` on disk and drop them from both the process and the page cache (the next access
reads the disk). Does nothing for a matrix in RAM.
"""
function evict!(P::SymPacked)
    spilled(P) || return P
    Mmap.sync!(P.buf, _MS_SYNC)               # dirty pages cannot be dropped before they are written
    Mmap.madvise!(P.buf, Mmap.MADV_DONTNEED)
    _fadvise_dontneed(fd(P.io), 0, 0)
    GC.@preserve P _invalidate_pages!(pointer(P.buf), sizeof(P.buf))   # macOS (no posix_fadvise)
    P
end

_after_pass!(P::SymPacked) = (P.evict && evict!(P); nothing)

"""
Discard the contents of A on disk (fallocate FALLOC_FL_ZERO_RANGE keeps the space but marks it unwritten, so the next
access gets zero pages without reading the disk). Called before A is overwritten. A then holds +0. Return false if
this is not possible (A is unchanged), which is always the case outside Linux.
"""
function _discard!(A::SymPacked)
    (spilled(A) && Sys.islinux()) || return false
    Mmap.madvise!(A.buf, Mmap.MADV_DONTNEED)
    r = ccall(:fallocate, Cint, (Cint, Cint, Int64, Int64), fd(A.io), 0x10 | 0x01, 0, sizeof(A.buf))   # ZERO_RANGE | KEEP_SIZE
    r == 0
end

# words of columns c1:c2 in the packed storage (1-based)
_col_words(A::SymPacked, c1::Int, c2::Int) = (A.stride * _pidx(A.M, c1, c1) + 1, A.stride * (_pidx(A.M, A.M, c2) + 1))

"Write back the dirty pages of columns c1:c2 of A on disk (so that they can be dropped from the page cache)."
function _sync_cols!(A::SymPacked, c1::Int, c2::Int)
    spilled(A) || return nothing
    w1, w2 = _col_words(A, c1, c2)
    a, n = _page_span(pointer(A.buf, w1), 8(w2 - w1 + 1))
    r = ccall(:msync, Cint, (Ptr{Cvoid}, Csize_t, Cint), a, n, _MS_SYNC) # 4 on Linux, 0x10 on macOS, 0 on FreeBSD
    systemerror("msync", r != 0)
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
        _fadvise_dontneed(fd(A.io), off, n)
        _invalidate_pages!(a, n)                                     # macOS (no posix_fadvise)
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
    ps = UInt(_pagesize())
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

mutable struct _Prefetch
    done::Threads.Atomic{Int}        # blocks read (in order)
    used::Threads.Atomic{Int}        # blocks used (reading stays at most _PF_AHEAD blocks ahead)
    task::Task
end

const _PF_AHEAD = 4

"""
Start a reader of the column blocks ranges[1], ranges[2], … of the SymPacked matrices in `As`. Return nothing if none is
on disk or all are almost entirely in RAM. Call `_await(pf, q)` before computing block q, `_used!(pf)` after it, and
`_finish(pf)` at the end.
"""
function _prefetch(As::Tuple, ranges::Vector{UnitRange{Int}})
    any(A -> A isa SymPacked && spilled(A) && _resident_fraction(A.buf) < 0.95, As) || return nothing
    done = Threads.Atomic{Int}(0); used = Threads.Atomic{Int}(0)
    task = Threads.@spawn begin
        scratch = Vector{UInt8}(undef, 1 << 22)    # 4 MB per pread (short ccalls without safepoints)
        for (q, r) in enumerate(ranges)
            while q - used[] > _PF_AHEAD; sleep(0.001); end
            isempty(r) || for A in As
                A isa SymPacked && spilled(A) && _read_cols!(scratch, A, first(r), last(r), first(r))
            end
            done[] = q
        end
    end
    _Prefetch(done, used, task)
end

_prefetch(A::SymPacked, ranges) = _prefetch((A,), ranges)

_prefetch(A, ranges) = nothing

function _await(pf::_Prefetch, q::Int)
    while pf.done[] < q
        istaskdone(pf.task) && (wait(pf.task); break)       # rethrow an error of the reader here
        sleep(0.0005)
    end
    nothing
end

_used!(pf::_Prefetch) = (Threads.atomic_add!(pf.used, 1); nothing)

_finish(pf::_Prefetch) = (Threads.atomic_add!(pf.used, typemax(Int) ÷ 2); wait(pf.task); nothing)

_await(::Nothing, q) = nothing

_used!(::Nothing) = nothing

_finish(::Nothing) = nothing

"Split columns 1:M into blocks (multiples of nb columns) of about `bytes` on disk (column c has M − c + 1 elements)."
function _col_chunks(M::Int, elb::Int, nb::Int, bytes::Int)
    r = UnitRange{Int}[]; c1 = 1; acc = 0
    for k1 in 1:nb:M
        k2 = min(k1 + nb - 1, M)
        acc += elb * ((k2 - k1 + 1) * (M + 1) - (k1 + k2) * (k2 - k1 + 1) ÷ 2)
        (acc >= bytes || k2 == M) && (push!(r, c1:k2); c1 = k2 + 1; acc = 0)
    end
    r
end

const _PF_BYTES = Ref(64 << 20)          # smaller in tests to get more blocks

"Column blocks of a SymPacked on disk (multiples of nb columns, about _PF_BYTES each); nothing otherwise."
_stream_chunks(L::SymPacked, nb::Int) = spilled(L) ? _col_chunks(L.M, 8L.stride, nb, _PF_BYTES[]) : nothing

_stream_chunks(L, nb::Int) = nothing

"Before using column c, advance to the block containing c and wait for it (earlier blocks are marked used). With `rev` the blocks run backwards."
function _advance!(pf, ch, q::Int, c::Int, rev::Bool)
    while q == 0 || (rev ? c < first(ch[q]) : c > last(ch[q]))
        q > 0 && _used!(pf)
        q += 1
        _await(pf, q)
    end
    q
end
