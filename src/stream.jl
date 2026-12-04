# Read-ahead for a SymPacked on disk. When many threads fault in pages of different columns of a mapped file, a hard
# disk seeks between them. Here one reader reads the column blocks with pread, in the order in which the computation
# uses them, and the computation waits for its block. If the pages are almost all in RAM (mincore ≥ 95%), nothing is done.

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

"""
Discard the contents of A on disk (fallocate FALLOC_FL_ZERO_RANGE keeps the space but marks it unwritten, so the next
access gets zero pages without reading the disk). Called before A is overwritten. A then holds +0. Return false if
this is not possible (A is unchanged).
"""
function _discard!(A::SymPacked)
    spilled(A) || return false
    Mmap.madvise!(A.buf, Mmap.MADV_DONTNEED)
    r = ccall(:fallocate, Cint, (Cint, Cint, Int64, Int64), fd(A.io), 0x10 | 0x01, 0, sizeof(A.buf))   # ZERO_RANGE | KEEP_SIZE
    r == 0
end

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
