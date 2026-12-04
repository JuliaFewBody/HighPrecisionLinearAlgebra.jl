# Matrices on disk. The storage of a SymPacked is moved to a memory-mapped file that is deleted right after it is
# created, so the space is returned when the array is collected or the process exits. The type and the values are
# unchanged, so `chol_lower_ozaki!`, `symv!`, `shifted_lower!`, `llt_solve!` and `lowest_eig_si` accept it as is.
# The pages go through the OS page cache: with enough free memory they stay in RAM; otherwise they are reclaimed and
# read again. They are not counted as anonymous memory of the process.
# With `evict = true`, the pages are also dropped from the page cache after every full pass over the matrix
# (symv!, shifted_lower!, diagonal_scale!, the forward and backward sweeps of llt_solve!).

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
Create a file of n words in `dir`, map it, and delete the file (it occupies space only while mapped and is never left
behind). The space is allocated at once with posix_fallocate: otherwise pages written in parallel are placed on disk in
writeback order, and reading the columns back in order seeks every few pages.
"""
function _mmap_buf(dir::AbstractString, n::Int)
    path, io = mktemp(dir; cleanup=false)
    m = try
        r = ccall(:posix_fallocate, Cint, (Cint, Int64, Int64), fd(io), 0, 8n)
        r == 0 || @warn "posix_fallocate failed (errno $r); reading the matrix back may be slow"
        Mmap.mmap(io, Vector{UInt64}, n)      # a new file reads as zeros
    finally
        rm(path)
    end
    (m, io)
end

"""
    release_pages!(P::SymPacked) -> P

Release the pages of a `SymPacked` on disk from the resident memory of the process (dirty pages are written back by
the kernel later). The pages stay in the page cache (see `evict!`). Does nothing for a matrix in RAM.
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
    Mmap.sync!(P.buf)                         # dirty pages cannot be dropped before they are written
    Mmap.madvise!(P.buf, Mmap.MADV_DONTNEED)
    ccall(:posix_fadvise, Cint, (Cint, Int64, Int64, Cint), fd(P.io), 0, 0, 4)   # POSIX_FADV_DONTNEED
    P
end

_after_pass!(P::SymPacked) = (P.evict && evict!(P); nothing)

"""
Read the contents of P on disk into dst with pread (through the same page cache as the mapping). If almost all pages
are in the page cache (mincore ≥ 95%), chunks are read in parallel; otherwise one reader reads in order (parallel reads
from a hard disk seek).
"""
function _readbuf!(dst::Vector{UInt64}, P::SymPacked)
    length(dst) == length(P.buf) || throw(DimensionMismatch("storage sizes differ"))
    n = sizeof(dst); nt = Threads.nthreads()
    if nt > 1 && n >= (1 << 28) && _resident_fraction(P.buf) >= 0.95
        cs = cld(cld(n, 4nt), 4096) * 4096
        GC.@preserve dst @sync for off in 0:cs:n-1
            Threads.@spawn _pread_all!(fd(P.io), Ptr{UInt8}(pointer(dst)) + $off, min(cs, n - $off), $off)
        end
    else
        GC.@preserve dst _pread_all!(fd(P.io), Ptr{UInt8}(pointer(dst)), n, 0)
    end
    dst
end

# len bytes at offset off of the file into p (pread may return fewer bytes)
function _pread_all!(fd, p::Ptr{UInt8}, len::Int, off::Int)
    done = 0
    while done < len
        r = ccall(:pread, Cssize_t, (Cint, Ptr{UInt8}, Csize_t, Int64), fd, p + done, min(len - done, 1 << 30), off + done)
        r > 0 || error("pread failed (", r < 0 ? Libc.strerror(Libc.errno()) : "end of file", ")")
        done += r
    end
    nothing
end
"Fraction of the pages of a mapped array that are in the page cache (mincore)."
function _resident_fraction(m::Vector{UInt64})
    ps = 4096; len = sizeof(m); np = cld(len, ps)
    vec = Vector{UInt8}(undef, np)
    r = GC.@preserve m vec ccall(:mincore, Cint, (Ptr{Cvoid}, Csize_t, Ptr{UInt8}), pointer(m), len, vec)
    r == 0 || return 0.0
    count(v -> v & 0x01 != 0, vec) / np
end

"""
    spilled(P) -> Bool

Whether the storage of P is on disk (`spill!` or `SymPacked(M; dir)`).
"""
spilled(P::SymPacked) = P.spilled
spilled(::AbstractMatrix) = false
