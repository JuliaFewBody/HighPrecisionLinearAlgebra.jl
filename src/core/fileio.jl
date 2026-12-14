# File primitives for matrices on disk: a mapped, already deleted file; pread/pwrite of whole ranges; page residency.

"""
Create a file of n words in `dir`, map it, and delete the file (it occupies space only while mapped and is never left
behind). On Linux the space is allocated at once with posix_fallocate: otherwise pages written in parallel are placed on
disk in writeback order, and reading the columns back in order seeks every few pages (other systems: no preallocation).
"""
function _mmap_buf(dir::AbstractString, n::Int)
    path, io = mktemp(dir; cleanup=false)
    m = try
        if Sys.islinux()
            r = ccall(:posix_fallocate, Cint, (Cint, Int64, Int64), fd(io), 0, 8n)
            r == 0 || @warn "posix_fallocate failed (errno $r); reading the matrix back may be slow"
        end
        Mmap.mmap(io, Vector{UInt64}, n)      # a new file reads as zeros
    finally
        rm(path)
    end
    (m, io)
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

"Size of a memory page in bytes (4 KiB on most Linux systems, 16 KiB on Apple silicon)."
_pagesize() = Int(ccall(:getpagesize, Cint, ()))

"POSIX_FADV_DONTNEED: drop clean pages of the byte range of the file from the page cache (Linux only; elsewhere nothing)."
_fadvise_dontneed(fd, off, n) = (Sys.islinux() && ccall(:posix_fadvise, Cint, (Cint, Int64, Int64, Cint), fd, off, n, 4); nothing)

# msync flags. Linux: MS_SYNC = 4. macOS: MS_SYNC = 0x10, and 4 is MS_KILLPAGES, which on a file mapping only
# deactivates the pages (no write-back; they stay in the page cache). FreeBSD: MS_SYNC = 0 (4 is EINVAL there).
# `Mmap.MS_SYNC` is 4 on every system. Windows has no msync (the disk paths are not supported there).
const _MS_SYNC = Sys.isapple() ? Cint(0x10) : Sys.isfreebsd() ? Cint(0) : Cint(4)
const _MS_INVALIDATE = Cint(2)

"""
Write back the pages [a, a+n) of a shared file mapping and drop them from the page cache (macOS only; elsewhere
nothing, Linux uses `_fadvise_dontneed`). macOS has no posix_fadvise, and MADV_DONTNEED / MADV_FREE only deactivate
the pages of a file mapping: they stay in the unified buffer cache and in the resident size of the process.
msync(MS_SYNC | MS_INVALIDATE) writes the dirty pages and then frees the pages of the range, so the next access reads
the disk. `a` must be page-aligned. Privately mapped (copy-on-write) pages are not affected.
"""
function _invalidate_pages!(a::Ptr, n::Int)
    (Sys.isapple() && n > 0) || return nothing
    r = ccall(:msync, Cint, (Ptr{Cvoid}, Csize_t, Cint), a, n, _MS_SYNC | _MS_INVALIDATE)
    systemerror("msync", r != 0)
    nothing
end

"Fraction of the pages of a mapped array that are in the page cache (mincore)."
function _resident_fraction(m::Vector{UInt64})
    ps = _pagesize(); len = sizeof(m); np = cld(len, ps)
    vec = Vector{UInt8}(undef, np)
    r = GC.@preserve m vec ccall(:mincore, Cint, (Ptr{Cvoid}, Csize_t, Ptr{UInt8}), pointer(m), len, vec)
    r == 0 || return 0.0
    count(v -> v & 0x01 != 0, vec) / np
end

# the pages covering [p, p+n) (the end pages may be shared with neighboring columns; dropping them keeps the contents)
function _page_span(p::Ptr, n::Int)
    ps = _pagesize(); a = UInt(p) & ~UInt(ps - 1)
    (Ptr{Cvoid}(a), Int(cld(UInt(p) + n - a, ps) * ps))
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
