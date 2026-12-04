# File primitives for matrices on disk: a mapped, already deleted file; pread/pwrite of whole ranges; page residency.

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

# the pages covering [p, p+n) (the end pages may be shared with neighboring columns; dropping them keeps the contents)
function _page_span(p::Ptr, n::Int)
    ps = 4096; a = UInt(p) & ~UInt(ps - 1)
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
