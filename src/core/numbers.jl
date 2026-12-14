# Element types: in-place MPFR operations on BigFloat (no allocation), the packed element `PElem`, element access
# `_el`, and the bit counts and mantissa access used by the Ozaki scheme. Depends on nothing else in the package.
#
# Ordinary BigFloat arithmetic allocates a new object per operation, and the GC becomes the
# bottleneck of multithreaded inner loops. The kernels below write into an existing number.
# `mpfr_fma!` rounds once, so it is not bit-identical to a multiply followed by an add.
# A matrix that is updated in place must hold distinct BigFloat objects: the public `!` functions make them new at entry
# (`set_bigfloat_entry!`, src/core/storage.jl); internal code relies on that.
#
# Arguments may be a BigFloat, a `Ptr{BigFloat}` (an element of a `PackedMatrix`), or a `PElem`
# (an element of a `SymPacked`). Kernels fetch elements with `_el(A, i, j)`, so the same code
# runs on dense matrices and on the packed formats.

"""
An element of a `SymPacked`: `p` points to one word holding sign and exponent, followed by the limbs.
The MPFR struct is built on the stack for each call, so the storage holds no absolute addresses.
"""
struct PElem
    p::Ptr{UInt64}
    prec::Int
end

const MPFRArg = Union{BigFloat,Ptr{BigFloat},PElem}

@inline _p(x::BigFloat) = Base.unsafe_convert(Ref{BigFloat}, Base.cconvert(Ref{BigFloat}, x))

@inline _p(x::Ptr{BigFloat}) = x

# Same layout as MPFR's __mpfr_struct.
struct _MPFRHdr
    prec::Clong
    sign::Cint
    exp::Clong
    d::Ptr{UInt64}
end

# Sign and exponent in one word: (u << 1) | negative, with u = 0 (zero), 1 (NaN), 2 (Inf), or exponent + _EOFF.
# The zero word is +0, so zero-filled storage is a zero matrix.
const _EOFF = (Int64(1) << 61) + 3

const _EZERO = Base.MPFR.mpfr_special_exponent_zero

const _ENAN = Base.MPFR.mpfr_special_exponent_nan

const _EINF = Base.MPFR.mpfr_special_exponent_inf

@inline function _dec(w::UInt64)
    u = Int64(w >> 1); s = (w & 1) == 1 ? Cint(-1) : Cint(1)
    ex = u >= 3 ? u - _EOFF : u == 0 ? _EZERO : u == 1 ? _ENAN : _EINF
    s, ex
end

@inline function _enc(sign::Cint, ex::Clong)
    u = ex == _EZERO ? 0 : ex == _ENAN ? 1 : ex == _EINF ? 2 : ex + _EOFF
    (ex == _EZERO || ex == _ENAN || ex == _EINF || abs(ex) < (Int64(1) << 61)) || throw(OverflowError("exponent $ex out of range"))
    (UInt64(u) << 1) | UInt64(sign < 0)
end

@inline _hdr(x::PElem) = ((s, ex) = _dec(unsafe_load(x.p)); _MPFRHdr(x.prec, s, ex, x.p + 8))

@inline _mkref(x::PElem) = Ref(_hdr(x))

@inline _mkref(x) = nothing

@inline _ptr(x::PElem, r::Ref) = Ptr{BigFloat}(Base.unsafe_convert(Ptr{_MPFRHdr}, r))

@inline _ptr(x, ::Nothing) = _p(x)

@inline _alias(x::PElem, z::PElem) = x.p == z.p

@inline _alias(x, z) = false

@inline _wb!(z::PElem, r) = (h = r[]; unsafe_store!(z.p, _enc(h.sign, h.exp)); nothing)

@inline _wb!(z, r) = nothing

"""
Call `f(pz, px...)` with pointers to MPFR structs (`z` is the output). An input that is the same `PElem`
as `z` gets z's struct, so MPFR sees the aliasing. A `PElem` output has its sign and exponent written back.
"""
@inline function _mpcall(f::F, z, xs::Vararg{Any,N}) where {F,N}
    rz = _mkref(z); rs = map(_mkref, xs)
    GC.@preserve z xs rz rs begin
        pz = _ptr(z, rz)
        ps = ntuple(i -> _alias(xs[i], z) ? pz : _ptr(xs[i], rs[i]), Val(N))
        f(pz, ps...)
        _wb!(z, rz)
    end
    z
end

@inline _mpread(f::F, x) where {F} = (r = _mkref(x); GC.@preserve x r f(_ptr(x, r)))

@inline _el(A::AbstractMatrix{BigFloat}, i, j) = @inbounds A[i, j]
@inline _el(A::AbstractMatrix, i, j) = @inbounds A[i, j]                  # other element types

"Precision of the elements of A (used for scratch numbers)."
_prec(A::AbstractMatrix{BigFloat}) = isempty(A) ? precision(BigFloat) : precision(@inbounds A[1, 1])

const _RNDN = Int32(0)                 # round to nearest

const _PB = Ptr{BigFloat}

"z = x + y rounded to nearest, in place (MPFR; z, x, y: `BigFloat`, `Ptr{BigFloat}` or `PElem`; z may be one of x, y). Returns z."
mpfr_add!(z::MPFRArg, x::MPFRArg, y::MPFRArg) =
    _mpcall((pz, px, py) -> ccall((:mpfr_add, :libmpfr), Int32, (_PB, _PB, _PB, Int32), pz, px, py, _RNDN), z, x, y)

"z = x − y rounded to nearest, in place (as `mpfr_add!`)."
mpfr_sub!(z::MPFRArg, x::MPFRArg, y::MPFRArg) =
    _mpcall((pz, px, py) -> ccall((:mpfr_sub, :libmpfr), Int32, (_PB, _PB, _PB, Int32), pz, px, py, _RNDN), z, x, y)

"z = x·y rounded to nearest, in place (as `mpfr_add!`)."
mpfr_mul!(z::MPFRArg, x::MPFRArg, y::MPFRArg) =
    _mpcall((pz, px, py) -> ccall((:mpfr_mul, :libmpfr), Int32, (_PB, _PB, _PB, Int32), pz, px, py, _RNDN), z, x, y)

"z = x / y rounded to nearest, in place (as `mpfr_add!`)."
mpfr_div!(z::MPFRArg, x::MPFRArg, y::MPFRArg) =
    _mpcall((pz, px, py) -> ccall((:mpfr_div, :libmpfr), Int32, (_PB, _PB, _PB, Int32), pz, px, py, _RNDN), z, x, y)

"z = x*y + w with a single rounding."
mpfr_fma!(z::MPFRArg, x::MPFRArg, y::MPFRArg, w::MPFRArg) =
    _mpcall((pz, px, py, pw) -> ccall((:mpfr_fma, :libmpfr), Int32, (_PB, _PB, _PB, _PB, Int32), pz, px, py, pw, _RNDN), z, x, y, w)

"z = −x, in place (as `mpfr_add!`; exact when z has at least the precision of x)."
mpfr_neg!(z::MPFRArg, x::MPFRArg) = _mpcall((pz, px) -> ccall((:mpfr_neg, :libmpfr), Int32, (_PB, _PB, Int32), pz, px, _RNDN), z, x)

"z = x rounded to the precision of z, in place (as `mpfr_add!`)."
mpfr_set!(z::MPFRArg, x::MPFRArg) = _mpcall((pz, px) -> ccall((:mpfr_set, :libmpfr), Int32, (_PB, _PB, Int32), pz, px, _RNDN), z, x)

"z = √x rounded to nearest, in place (as `mpfr_add!`)."
mpfr_sqrt!(z::MPFRArg, x::MPFRArg) = _mpcall((pz, px) -> ccall((:mpfr_sqrt, :libmpfr), Int32, (_PB, _PB, Int32), pz, px, _RNDN), z, x)

"z = x·n for a machine integer n, rounded to nearest, in place (as `mpfr_add!`)."
mpfr_mul_si!(z::MPFRArg, x::MPFRArg, n::Integer) =
    _mpcall((pz, px) -> ccall((:mpfr_mul_si, :libmpfr), Int32, (_PB, _PB, Clong, Int32), pz, px, n, _RNDN), z, x)

"z = x·2ⁿ, in place (as `mpfr_add!`; exact unless the exponent range is exceeded)."
mpfr_mul_2si!(z::MPFRArg, x::MPFRArg, n::Integer) =
    _mpcall((pz, px) -> ccall((:mpfr_mul_2si, :libmpfr), Int32, (_PB, _PB, Clong, Int32), pz, px, n, _RNDN), z, x)

"z = exp(x) rounded to nearest, in place (as `mpfr_add!`)."
mpfr_exp!(z::MPFRArg, x::MPFRArg) = _mpcall((pz, px) -> ccall((:mpfr_exp, :libmpfr), Int32, (_PB, _PB, Int32), pz, px, _RNDN), z, x)

_sgn(x::MPFRArg) = _mpread(px -> ccall((:mpfr_sgn, :libmpfr), Int32, (_PB,), px), x)

"Pointer to the MPFR struct of a BigFloat (use inside `GC.@preserve x`)."
mpfr_ptr(x::BigFloat) = _p(x)

"z = b^n (n ≥ 1) by binary powering; x is scratch (mpfr_pow_si allocates internally)."
function mpfr_powi!(z::BigFloat, b::BigFloat, n::Int, x::BigFloat)
    mpfr_set!(x, b); first = true
    while true
        if isodd(n)
            first ? mpfr_set!(z, x) : mpfr_mul!(z, z, x); first = false
        end
        n >>= 1
        n == 0 && return z
        mpfr_mul!(x, x, x)
    end
end

nbits_of(::Type{MultiFloat{Float64,N}}) where {N} = 53N

nbits_of(::Type{Float64}) = 53

@inline _el(A::AbstractMatrix{T}, i, j) where {T<:MultiFloat} = @inbounds A[i, j]

_nbits(A::AbstractMatrix{T}) where {T} = nbits_of(T)

_nbits(A::AbstractMatrix{BigFloat}) = _prec(A)

_nbits(A::AbstractMatrix{PElem}) = isempty(A) ? precision(BigFloat) : first(A).prec

"β bits (β ≤ 63) at bit position pos of the non-negative integer stored in the n limbs at d."
@inline function _getbits(d::Ptr{UInt64}, n::Int, pos::Int, β::Int)
    k = pos >> 6; sh = pos & 63
    k < n || return UInt64(0)
    v = unsafe_load(d, k + 1) >> sh
    sh + β > 64 && k + 1 < n && (v |= unsafe_load(d, k + 2) << (64 - sh))
    v & ((UInt64(1) << β) - 1)
end

# Prefetch a BigFloat (2026-12-11). In Julia ≥ 1.11 a BigFloat is one Memory object: its length and data pointer, then
# inline the MPFR header and the limbs. Elements made by arithmetic lie scattered in memory, and reading their limbs
# waited on memory. The lines are prefetched from the object's address alone (no load, so no wait for the prefetch
# itself): digits of scattered elements 44 → 9.5 ns per element at 212 bits, 110 → 18 at 400 bits, 1 thread, about
# as fast as contiguous ones (docs/worklog/2026-12-11_1228.md).
@static if isdefined(Base, :Memory) && fieldcount(BigFloat) == 1 && fieldtype(BigFloat, 1) <: Memory
    @inline _prefetch_addr(a::UInt) = Base.llvmcall(("""declare void @llvm.prefetch.p0(ptr, i32, i32, i32)
        define void @entry(i64 %a) {
          %p = inttoptr i64 %a to ptr
          call void @llvm.prefetch.p0(ptr %p, i32 0, i32 3, i32 1)
          ret void
        }""", "entry"), Cvoid, Tuple{UInt}, a)
    "Bytes of the Memory object of x (its length and pointer, then the data inline)."
    @inline _el_bytes(x::BigFloat) = 16 + 8length(getfield(x, :d))
    @inline function _prefetch_el(x::BigFloat, nb::Int)
        a = UInt(pointer_from_objref(getfield(x, :d)))
        for o in 0:64:nb-1; _prefetch_addr(a + UInt(o)); end
        _prefetch_addr(a + UInt(nb - 1))
    end
end
"Bytes to prefetch for elements like x (`_prefetch_el`); 0 for types that are not prefetched."
@inline _el_bytes(x) = 0
"Prefetch the nb bytes of the element x into the cache (BigFloat with Julia ≥ 1.11; otherwise nothing). Never changes a value."
@inline _prefetch_el(x, nb::Int) = nothing

"MPFR exponent (x = 0.1… × 2^exp; zero, NaN and Inf have special values near −2^63)."
@inline _mpfr_exp(x::Union{BigFloat,Ptr{BigFloat}}) = GC.@preserve x unsafe_load(Ptr{Clong}(Ptr{UInt8}(_p(x)) + 16))

@inline _mpfr_exp(x::PElem) = _dec(unsafe_load(x.p))[2]

"(prec, sign, exponent, limb pointer) of an MPFR number; use inside GC.@preserve x."
@inline function _mpfr_parts(x::Union{BigFloat,Ptr{BigFloat}})
    p = Ptr{UInt8}(_p(x))
    (unsafe_load(Ptr{Clong}(p)), unsafe_load(Ptr{Cint}(p + 8)), unsafe_load(Ptr{Clong}(p + 16)), unsafe_load(Ptr{Ptr{UInt64}}(p + 24)))
end

@inline _mpfr_parts(x::PElem) = ((s, ex) = _dec(unsafe_load(x.p)); (x.prec, s, ex, x.p + 8))
