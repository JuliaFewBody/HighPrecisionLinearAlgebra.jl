# Matrix storage: `SymPacked` (packed lower triangle of a symmetric BigFloat matrix, in RAM or on disk),
# `PackedMatrix` (small dense BigFloat scratch matrix), `fresh` and copies.
#
# SymPacked: the lower triangle of a symmetric matrix in one Vector{UInt64}; each element is one word of sign and
# exponent followed by its limbs. No MPFR struct is stored (it is built on the stack per operation, see `PElem`),
# so the storage has no absolute addresses and no objects for the GC to trace. About 1/3 of the memory of a dense
# Matrix{BigFloat}. `_el` returns a `PElem`, so the BigFloat kernels run unchanged on it.
# PackedMatrix: a small dense BigFloat matrix with whole MPFR structs stored contiguously (an element pointer is a
# valid mpfr_t). Used for scratch.

"""
    SymPacked(M; precision=precision(BigFloat), dir=nothing, evict=false)
    SymPacked(A::AbstractMatrix{BigFloat})

A symmetric BigFloat matrix that stores only the lower triangle. `P[i, j]` with i < j returns `P[j, i]`
(as a new BigFloat; slow). The Cholesky routines overwrite the lower triangle with the factor, after which `P`
is the factor L for `llt_solve!`. Different elements may be written from different threads.

With `dir`, the storage is a memory-mapped file in that directory instead of RAM (see `spill!`); a new matrix is +0.
"""
mutable struct SymPacked <: AbstractMatrix{BigFloat}
    M::Int
    prec::Int
    stride::Int              # words per element (1 + limbs)
    buf::Vector{UInt64}
    spilled::Bool            # buf is a memory-mapped file (`spill!`)
    evict::Bool              # drop the pages from the page cache after each pass over the matrix
    io::Union{Nothing,IOStream}   # the mapped (already deleted) file
end

SymPacked(M::Int, prec::Int, stride::Int, buf::Vector{UInt64}) = SymPacked(M, prec, stride, buf, false, false, nothing)

function SymPacked(M::Int; precision::Integer=precision(BigFloat), dir::Union{Nothing,AbstractString}=nothing, evict::Bool=false)
    stride = _sym_stride(precision)
    n = stride * (M * (M + 1) ÷ 2)
    dir === nothing && return SymPacked(M, Int(precision), stride, _zerobuf!(Vector{UInt64}(undef, n)))
    m, io = _mmap_buf(dir, n)                      # a new file reads as zeros, i.e. +0
    SymPacked(M, Int(precision), stride, m, true, evict, io)
end

function SymPacked(A::AbstractMatrix{BigFloat})
    M = size(A, 1)
    P = SymPacked(M; precision=_prec(A))
    _foreach_tri_cols(M) do cols
        for j in cols, i in j:M; mpfr_set!(_el(P, i, j), _el(A, i, j)); end
    end
    P
end

_nlimbs(prec::Integer) = Int(ccall((:mpfr_custom_get_size, :libmpfr), Csize_t, (Clong,), prec)) ÷ 8

_sym_stride(prec::Integer) = 1 + _nlimbs(prec)

"Bytes per element of a SymPacked at the given precision."
sympacked_elbytes(prec::Integer=precision(BigFloat)) = 8 * _sym_stride(prec)

"Fill with zeros (+0 for SymPacked); in parallel for large buffers so pages land on the threads that use them."
function _zerobuf!(buf::Vector{UInt64})
    n = length(buf); base = pointer(buf)
    GC.@preserve buf begin
        if n < 1 << 18 || Threads.nthreads() == 1
            fill!(buf, 0)
        else
            @sync for c in Iterators.partition(0:n-1, cld(n, 4Threads.nthreads()))
                Threads.@spawn ccall(:memset, Ptr{Cvoid}, (Ptr{Cvoid}, Cint, Csize_t), base + 8 * $(first(c)), 0, 8 * $(length(c)))
            end
        end
    end
    buf
end

# 0-based index of element (i, j), i ≥ j. Column j (length M − j + 1) is contiguous.
@inline _pidx(M, i, j) = (j - 1) * M - ((j - 1) * (j - 2)) ÷ 2 + (i - j)

@inline function _el(P::SymPacked, i, j)
    i < j && ((i, j) = (j, i))
    PElem(pointer(P.buf) + 8 * P.stride * _pidx(P.M, i, j), P.prec)
end

_prec(P::SymPacked) = P.prec

Base.size(P::SymPacked) = (P.M, P.M)

Base.IndexStyle(::Type{SymPacked}) = IndexCartesian()

function Base.getindex(P::SymPacked, i::Int, j::Int)
    @boundscheck checkbounds(P, i, j)
    x = BigFloat(; precision=P.prec)
    GC.@preserve P mpfr_set!(x, _el(P, i, j))
end

function Base.setindex!(P::SymPacked, v, i::Int, j::Int)
    @boundscheck checkbounds(P, i, j)
    x = v isa BigFloat ? v : BigFloat(v; precision=P.prec)
    GC.@preserve P mpfr_set!(_el(P, i, j), x)
    v
end

Base.copy(P::SymPacked) = SymPacked(P.M, P.prec, P.stride, _copybuf!(Vector{UInt64}(undef, length(P.buf)), P))

"Copy the values of Q into P (same size and precision; P's storage is reused)."
function Base.copyto!(P::SymPacked, Q::SymPacked)
    (P.M == Q.M && P.prec == Q.prec) || throw(DimensionMismatch("size or precision differs"))
    _copybuf!(P.buf, Q); P
end

_copybuf!(dst::Vector{UInt64}, Q::SymPacked) = (spilled(Q) ? _readbuf!(dst, Q) : _pcopyto!(dst, Q.buf); _after_pass!(Q); dst)

"Copy in parallel chunks (pages of the new buffer are placed on the NUMA node of the thread that writes them)."
function _pcopyto!(dst::Vector{UInt64}, src::Vector{UInt64})
    n = length(src); nt = Threads.nthreads()
    (nt == 1 || n < (1 << 22)) && return copyto!(dst, src)
    @sync for c in Iterators.partition(1:n, cld(n, 4nt))
        Threads.@spawn copyto!(dst, first(c), src, first(c), length(c))
    end
    dst
end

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

"""
    spilled(P) -> Bool

Whether the storage of P is on disk (`spill!` or `SymPacked(M; dir)`).
"""
spilled(P::SymPacked) = P.spilled

spilled(::AbstractMatrix) = false

"Called after each full pass over a matrix (drops the pages of a `SymPacked` on disk with `evict = true`, spill.jl)."
_after_pass!(A) = nothing

"A copy whose elements are distinct objects (a BigFloat matrix that may be overwritten in place)."
fresh(A::AbstractMatrix) = Matrix{eltype(A)}(copy(A))

fresh(A::AbstractMatrix{BigFloat}) = BigFloat[BigFloat(a; precision=precision(a)) + 0 for a in A]

fresh(v::AbstractVector) = Vector{eltype(v)}(copy(v))

fresh(v::AbstractVector{BigFloat}) = BigFloat[BigFloat(a; precision=precision(a)) + 0 for a in v]

fresh(P::SymPacked) = copy(P)

LinearAlgebra.tril!(P::SymPacked) = P

_transpose_block(P::SymPacked, rows, cols) = PElem[_el(P, j, i) for i in cols, j in rows]

function _transpose_block(A::AbstractMatrix{T}, rows, cols) where {T}
    X = Matrix{T}(undef, length(cols), length(rows))
    @inbounds for (jj, j) in enumerate(rows), (ii, i) in enumerate(cols)
        X[ii, jj] = A[j, i]
    end
    X
end

"""
    copy_leading!(A, L) -> A

Copy the lower triangle of L (m×m) into the leading m×m block of A (M ≥ m, same precision); the rest of A is untouched.
Used to restart a Cholesky factorization: `copy_leading!(A, L); chol_lower_ozaki!(A; done=m)`.
"""
function copy_leading!(A::SymPacked, L::SymPacked)
    m = L.M
    (A.M >= m && A.prec == L.prec) || throw(DimensionMismatch("size or precision differs"))
    st = A.stride
    GC.@preserve A L begin
        pa = pointer(A.buf); pl = pointer(L.buf)
        _foreach_tri_cols(m) do cols
            for j in cols
                unsafe_copyto!(pa + 8 * st * _pidx(A.M, j, j), pl + 8 * st * _pidx(m, j, j), st * (m - j + 1))
            end
        end
    end
    _after_pass!(L)
    A
end

function copy_leading!(A::AbstractMatrix{T}, L::AbstractMatrix{T}) where {T}
    m = size(L, 1)
    size(A, 1) >= m || throw(DimensionMismatch("A is smaller than L"))
    @inbounds for j in 1:m, i in j:m; A[i, j] = L[i, j]; end
    A
end

"Dense copy (both triangles, distinct elements)."
function Base.Matrix(P::SymPacked)
    A = Matrix{BigFloat}(undef, P.M, P.M)
    _foreach_tri_cols(P.M) do cols
        for j in cols, i in j:P.M
            A[i, j] = P[i, j]
            i > j && (A[j, i] = P[i, j])
        end
    end
    A
end

# Serialization writes the values only (a matrix on disk is read back into RAM).
function Serialization.serialize(s::AbstractSerializer, P::SymPacked)
    Serialization.writetag(s.io, Serialization.OBJECT_TAG)
    serialize(s, SymPacked)
    serialize(s, P.M); serialize(s, P.prec); serialize(s, P.stride); serialize(s, P.buf)
end

function Serialization.deserialize(s::AbstractSerializer, ::Type{SymPacked})
    M = deserialize(s); prec = deserialize(s); stride = deserialize(s); buf = deserialize(s)
    nl = _nlimbs(prec)
    stride == 1 + nl && return SymPacked(M, prec, stride, buf)
    stride == 4 + nl || error("SymPacked: $stride words per element do not match precision $prec")
    SymPacked(M, prec, 1 + nl, _from_mpfr_layout(buf, nl))
end

"Convert storage with whole MPFR structs per element (4 words + nl limbs; an earlier layout) to sign/exponent + limbs."
function _from_mpfr_layout(old::Vector{UInt64}, nl::Int)
    n = length(old) ÷ (4 + nl)
    new = Vector{UInt64}(undef, (1 + nl) * n)
    GC.@preserve old new _foreach_chunk(0:n-1) do ks
        for k in ks
            po = pointer(old) + 8 * (4 + nl) * k; pn = pointer(new) + 8 * (1 + nl) * k
            sg = unsafe_load(Ptr{Cint}(po + 8)); ex = unsafe_load(Ptr{Clong}(po + 16))
            unsafe_store!(pn, _enc(sg, ex))
            for l in 1:nl; unsafe_store!(pn, unsafe_load(Ptr{UInt64}(po + 32), l), l + 1); end
        end
    end
    new
end

"""
    PackedMatrix(m, n; precision=precision(BigFloat), malloc=false)

A dense BigFloat matrix (column major) with the MPFR structs and limbs in one `Vector{UInt64}`; initialized to +0.
`_el(A, i, j)` is a `Ptr{BigFloat}` that can be passed to the `mpfr_*!` kernels. With `malloc=true` the storage is
outside the GC and must be released with `free!`.
"""
mutable struct PackedMatrix <: AbstractMatrix{BigFloat}
    m::Int
    n::Int
    prec::Int
    stride::Int
    buf::Vector{UInt64}
end

function PackedMatrix(m::Int, n::Int; precision::Integer=precision(BigFloat), malloc::Bool=false)
    stride = 4 + _nlimbs(precision); N = stride * m * n
    buf = !malloc || N == 0 ? Vector{UInt64}(undef, N) :
          ((p = Libc.malloc(8N)) == C_NULL ? throw(OutOfMemoryError()) : unsafe_wrap(Array, Ptr{UInt64}(p), N; own=false))
    PackedMatrix(m, n, Int(precision), stride, _initbuf!(buf, stride, Int(precision)))
end

"Release the storage of a `PackedMatrix(…; malloc=true)` (P becomes 0×0)."
free!(P::PackedMatrix) = (isempty(P.buf) || Libc.free(pointer(P.buf)); P.buf = UInt64[]; P.m = 0; P.n = 0; nothing)

"Write the MPFR headers (precision, +0, d pointing at the element's own limbs) and zero the limbs."
function _initbuf!(buf::Vector{UInt64}, stride::Int, prec::Int)
    n = length(buf) ÷ stride; base = pointer(buf)
    GC.@preserve buf begin
        if n < 1 << 15 || Threads.nthreads() == 1
            _initbuf_range!(base, stride, prec, 0, n - 1)
        else
            @sync for c in Iterators.partition(0:n-1, cld(n, 4Threads.nthreads()))
                Threads.@spawn _initbuf_range!(base, stride, prec, $(first(c)), $(last(c)))
            end
        end
    end
    buf
end

function _initbuf_range!(base::Ptr{UInt64}, stride::Int, prec::Int, lo::Int, hi::Int)
    for k in lo:hi
        p = base + 8 * stride * k
        unsafe_store!(Ptr{Clong}(p), Clong(prec))
        unsafe_store!(Ptr{UInt64}(p + 8), UInt64(1))             # sign = +1 (Cint) and padding
        unsafe_store!(Ptr{Clong}(p + 16), _EZERO)
        unsafe_store!(Ptr{Ptr{UInt64}}(p + 24), Ptr{UInt64}(p + 32))
        for l in 5:stride; unsafe_store!(Ptr{UInt64}(p), UInt64(0), l); end
    end
end

@inline _el(P::PackedMatrix, i, j) = Ptr{BigFloat}(pointer(P.buf) + 8 * P.stride * ((j - 1) * P.m + (i - 1)))

_prec(P::PackedMatrix) = P.prec

Base.size(P::PackedMatrix) = (P.m, P.n)

Base.IndexStyle(::Type{PackedMatrix}) = IndexCartesian()

function Base.getindex(P::PackedMatrix, i::Int, j::Int)
    @boundscheck checkbounds(P, i, j)
    x = BigFloat(; precision=P.prec)
    GC.@preserve P mpfr_set!(x, _el(P, i, j))
end

function Base.setindex!(P::PackedMatrix, v, i::Int, j::Int)
    @boundscheck checkbounds(P, i, j)
    x = v isa BigFloat ? v : BigFloat(v; precision=P.prec)
    GC.@preserve P mpfr_set!(_el(P, i, j), x)
    v
end

function Base.copy(P::PackedMatrix)                     # the copy's d pointers must point at its own limbs
    Q = PackedMatrix(P.m, P.n, P.prec, P.stride, copy(P.buf))
    GC.@preserve Q for k in 0:length(Q.buf)÷Q.stride-1
        p = pointer(Q.buf) + 8 * Q.stride * k
        unsafe_store!(Ptr{Ptr{UInt64}}(p + 24), Ptr{UInt64}(p + 32))
    end
    Q
end
