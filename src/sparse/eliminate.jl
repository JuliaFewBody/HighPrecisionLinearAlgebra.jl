# The elimination of `SparseElimination` for eight matrices at a time, on all threads.

"-1/x of the pivots of a group. bad: lanes in which a pivot was zero (only modulo primes)."
@inline function _neg_inv_group!(b::_LazyArith, piv::Ptr, n::Int, bad)
    s = 64_nval(b)
    for k in 0:n-1; _store_vec(piv + s * k, _neg_inv(b, _load_val(b, piv + s * k))); end
    bad
end
# One inverse for the product of all pivots; c[k] = x[1] ... x[k] R^(1-k), and d = R^2/c[k] on the way back.
@inline function _neg_inv_group!(b::_LazyMod, piv::Ptr, n::Int, bad)
    aux = piv + 64_PIVOT_GROUP; c = _load_val(b, piv); _store_vec(aux, c)
    for k in 1:n-1; c = _value_mul(b, c, _load_val(b, piv + 64k)); _store_vec(aux + 64k, c); end
    bad |= _mod_int(b, c[1]) == _WU(0)
    d = _mod_inv(b, c)
    for k in n-1:-1:0
        x = _load_val(b, piv + 64k); s = d
        k > 0 && (s = _value_mul(b, _load_val(b, aux + 64(k - 1)), d); d = _value_mul(b, x, d))
        i = _mod_int(b, s[1]); _store_vec(piv + 64k, (_mod_value(b, _bits(b.p) - i),))
    end
    bad
end

const _SPARSE_TEAM = Ref(0)                 # threads that share one elimination; 0: chosen by `_team_size`

"""
Threads for the same eight matrices. One is best as long as the finished rows of all threads fit in their caches, or nearly so; with more data,
threads that share the rows read much less from memory. With fewer groups of points than threads, the threads that are left help if there is
enough work. More than eight threads for one elimination are slower again (measured on processors with a cache for each eight cores).
"""
function _team_size(b, S, nchunks)
    _SPARSE_TEAM[] > 0 && return _SPARSE_TEAM[]
    data = 64_nval(b) * (S.nval + S.nres) ÷ (40 << 20); spare = min(_nthreads() ÷ nchunks, S.ops * _nval(b) ÷ 200_000)
    clamp(max(data, spare), 1, 8)
end

"Memory of one task: accumulators (cleared), values, and the pivots of a group."
struct _SparseWork; w::Vector{_NT8}; v::Vector{_NT8}; piv::Vector{_NT8}; end
function _SparseWork(b::_LazyArith, S::SparseElimination, v=Vector{_NT8}(undef, _nval(b) * (S.nval + S.nres)))
    w = Vector{_NT8}(undef, _nacc(b) * S.nslot); s = 64_nacc(b); z = _acc_zero(b)
    GC.@preserve w for k in 0:S.nslot-1; _store_vec(pointer(w) + s * k, z); end
    _SparseWork(w, v, Vector{_NT8}(undef, 2_PIVOT_GROUP * _nval(b)))
end

"Eliminate eight matrices; par: the parameters as values. The results are the last S.nres values. Returned is what `_note_pivot` keeps."
function _eliminate8!(b::B, S::SparseElimination, work::_SparseWork, par::Vector{_NT8}) where {B<:_LazyArith}
    w, v, piv = work.w, work.v, work.piv; bad = _note_none(b); na = 64_nacc(b); nv = 64_nval(b); z = _acc_zero(b)
    GC.@preserve w v piv par @inbounds begin
        W = pointer(w) - na; V = pointer(v) - nv; P = pointer(par) - nv; Q = pointer(piv)
        for g in 1:length(S.group)
            rows = g < length(S.group) ? (S.group[g]:S.group[g+1]-1) : (S.nrow+1:length(S.piv))
            for i in rows
                _eliminate_row!(b, S, i, W, V, P, na, nv)
                o = V + nv * (S.val[i] - S.pptr[i])
                if i <= S.nrow
                    p = W + na * S.piv[i]; a = _load_acc(b, p); x = _acc_round(b, a); bad = _note_pivot(b, bad, a, x)
                    _store_vec(Q + nv * (i - first(rows)), x); _store_vec(p, z)
                end
                for q in S.pptr[i]:S.pptr[i+1]-1
                    p = W + na * S.pcol[q]; _store_vec(o + nv * q, _acc_round(b, _load_acc(b, p))); _store_vec(p, z)
                end
                for q in S.dptr[i]:S.dptr[i+1]-1; _store_vec(W + na * S.dcol[q], z); end
            end
            g == length(S.group) && break
            bad = _neg_inv_group!(b, Q, length(rows), bad)
            for i in rows
                s = _load_val(b, Q + nv * (i - first(rows))); o = V + nv * (S.val[i] - 1)
                for q in 1:S.pptr[i+1]-S.pptr[i]; _store_vec(o + nv * q, _value_mul(b, _load_val(b, o + nv * q), s)); end
            end
        end
    end
    bad
end
"The entries of row i and all pivot rows it uses, summed in the accumulators."
@inline function _eliminate_row!(b::B, S::SparseElimination, i::Int, W, V, P, na, nv) where {B}
    z = _acc_zero(b); left = _max_terms(b)
    @inbounds for k in S.eptr[i]:S.eptr[i+1]-1
        p = W + na * S.ecol[k]; _store_vec(p, _acc_mul(b, _load_acc(b, p), _value(b, S.ecoef[k]), _load_val(b, P + nv * S.epar[k])))
        (left -= 1) == 0 && (_carry_row!(b, S, i, S.uptr[i], W, na); left = _max_terms(b) - 1)
    end
    @inbounds for k in S.uptr[i]:S.uptr[i+1]-1
        u = S.use[k]; p = W + na * S.piv[u]; x = _acc_round(b, _load_acc(b, p)); _store_vec(p, z)
        r = S.pptr[u]:S.pptr[u+1]-1; o = V + nv * (S.val[u] - S.pptr[u])
        if _is_unit(b, x)
            for q in r; p = W + na * S.pcol[q]; _store_vec(p, _acc_unit(b, _load_acc(b, p), x, _load_val(b, o + nv * q))); end
        elseif _is_real(b, x)
            for q in r; p = W + na * S.pcol[q]; _store_vec(p, _acc_real(b, _load_acc(b, p), x, _load_val(b, o + nv * q))); end
        else
            for q in r; p = W + na * S.pcol[q]; _store_vec(p, _acc_mul(b, _load_acc(b, p), x, _load_val(b, o + nv * q))); end
        end
        (left -= 1) == 0 && (_carry_row!(b, S, i, k + 1, W, na); left = _max_terms(b) - 1)
    end
    nothing
end
"Carries in all accumulators that row i still needs when it goes on with step k."
@noinline function _carry_row!(b::B, S::SparseElimination, i::Int, k::Int, W, na) where {B}
    f(c) = (p = W + na * c; _store_vec(p, _acc_carry(b, _load_acc(b, p))))
    @inbounds begin
        for j in k:S.uptr[i+1]-1; f(S.piv[S.use[j]]); end
        S.piv[i] > 0 && f(S.piv[i])
        for q in S.pptr[i]:S.pptr[i+1]-1; f(S.pcol[q]); end
        for q in S.dptr[i]:S.dptr[i+1]-1; f(S.dcol[q]); end
    end
    nothing
end

"""
Several threads that eliminate the same eight matrices: they share the finished rows, and with them the cache. Rows are given out in their
order; a thread waits until the rows that it uses are finished, and until no row uses the places that it overwrites any more.
"""
struct _SparseTeam
    works::Vector{_SparseWork}
    done::Vector{Int32}         # done[i] == round: row i is finished
    behind::Vector{Int}         # rows 1:behind[i] must be finished before row i is stored
    next::Threads.Atomic{Int}
    front::Threads.Atomic{Int}  # rows 1:front are finished
    round::Base.RefValue{Int32}
end
function _SparseTeam(b::_LazyArith, S::SparseElimination, n::Int)
    first_ = _SparseWork(b, S); works = [first_]
    for _ in 2:n; w = _SparseWork(b, S, first_.v); push!(works, w); end
    ng = length(S.group) - 1; behind = fill(S.group[max(1, ng + 1 - _VALUE_LAG)] - 1, length(S.piv))
    for g in 1:ng, i in S.group[g]:S.group[g+1]-1; behind[i] = S.group[max(1, g - _VALUE_LAG)] - 1; end
    _SparseTeam(works, zeros(Int32, length(S.piv)), behind, Threads.Atomic{Int}(1), Threads.Atomic{Int}(0), Ref(Int32(0)))
end
@inline _is_done(d::Ptr{Int32}, i, r) = unsafe_load(d, i, :acquire) == r
@noinline function _wait_row(d::Ptr{Int32}, i::Int, r::Int32)
    k = 0
    while !_is_done(d, i, r)
        k += 1
        if k <= 2000; GC.safepoint(); ccall(:jl_cpu_pause, Cvoid, ())
        else yield(); Libc.systemsleep(2e-5); end              # the thread with that row is perhaps not running: leave the processor to it
    end
end
function _eliminate8!(b::_LazyArith, S::SparseElimination, team::_SparseTeam, par::Vector{_NT8})
    team.next[] = 1; team.front[] = 0; team.round[] += Int32(1); bad = fill(_note_none(b), length(team.works))
    @sync for t in eachindex(bad); @_spawn (bad[t] = _team_rows!(b, S, team, team.works[t], par)); end
    reduce(_note_join, bad)
end
function _team_rows!(b::B, S::SparseElimination, team::_SparseTeam, work::_SparseWork, par::Vector{_NT8}) where {B<:_LazyArith}
    w, v, piv, done = work.w, work.v, work.piv, team.done; bad = _note_none(b); na = 64_nacc(b); nv = 64_nval(b); z = _acc_zero(b); r = team.round[]
    GC.@preserve w v piv par done @inbounds begin
        W = pointer(w) - na; V = pointer(v) - nv; P = pointer(par) - nv; Q = pointer(piv); F = pointer(done)
        while (i = Threads.atomic_add!(team.next, 1)) <= length(S.piv)
            for k in S.uptr[i]:S.uptr[i+1]-1; u = Int(S.use[k]); _is_done(F, u, r) || _wait_row(F, u, r); end
            _eliminate_row!(b, S, i, W, V, P, na, nv)
            f = team.front[]
            if f < team.behind[i]
                while f < team.behind[i]; f += 1; _is_done(F, f, r) || _wait_row(F, f, r); end
                Threads.atomic_max!(team.front, f)
            end
            o = V + nv * (S.val[i] - S.pptr[i])
            if i <= S.nrow
                p = W + na * S.piv[i]; a = _load_acc(b, p); x = _acc_round(b, a); bad = _note_pivot(b, bad, a, x); _store_vec(Q, x); _store_vec(p, z)
                bad = _neg_inv_group!(b, Q, 1, bad); s = _load_val(b, Q)
                for q in S.pptr[i]:S.pptr[i+1]-1
                    p = W + na * S.pcol[q]; _store_vec(o + nv * q, _value_mul(b, _acc_round(b, _load_acc(b, p)), s)); _store_vec(p, z)
                end
            else
                for q in S.pptr[i]:S.pptr[i+1]-1; p = W + na * S.pcol[q]; _store_vec(o + nv * q, _acc_round(b, _load_acc(b, p))); _store_vec(p, z); end
            end
            for q in S.dptr[i]:S.dptr[i+1]-1; _store_vec(W + na * S.dcol[q], z); end
            unsafe_store!(F, r, i, :release)
        end
    end
    bad
end
_values(w::_SparseWork) = w
_values(t::_SparseTeam) = t.works[1]

"put(b, work, points, bad) after the elimination of each group of eight points, on all threads. arith(points): the arithmetic; get(k, j): parameter k of point j."
function _eliminate_points(arith::F, get::G, put::H, S::SparseElimination, npoints::Int) where {F,G,H}
    chunks = [min.(j:j+7, npoints) for j in 1:8:npoints]; next = Threads.Atomic{Int}(1)
    most = _team_size(arith(chunks[1]), S, length(chunks)); teams = min(length(chunks), cld(_nthreads(), most)); size_(t) = min(most, fld(_nthreads() + teams - t, teams))
    run_ = function (t)
        b = arith(chunks[1]); work = size_(t) > 1 ? _SparseTeam(b, S, size_(t)) : _SparseWork(b, S); par = Vector{_NT8}(undef, _nval(b) * S.npar); nv = 64_nval(b)
        while (c = Threads.atomic_add!(next, 1)) <= length(chunks)
            js = chunks[c]; b = arith(js)
            GC.@preserve par for k in 1:S.npar; _store_vec(pointer(par) + nv * (k - 1), _parameter(b, ntuple(l -> get(k, js[l]), Val(8)))); end
            bad = _eliminate8!(b, S, work, par); put(b, _values(work), js, bad)
        end
    end
    teams <= 1 ? run_(1) : @sync(for t in 1:teams; @_spawn run_(t); end)
    nothing
end
@inline _parameter(b::_LazyArith, x::NTuple{8}) = _from_lanes(b, x)
@inline _parameter(b::_LazyMod, x::NTuple{8,UInt64}) = _value_mul(b, (_mod_value(b, _WU(x)),), (_mod_value(b, b.r2),))

_lazy_arith(::Type{MultiFloat{Float64,N}}) where {N} = 2 <= N <= 4 ? _LazyMF{N}() : nothing
_lazy_arith(::Type{WideFloat{D}}) where {D} = D < 3 ? nothing : _ifma_ok() ? _LazyWide{D,true}() : _LazyWide{D,false}()
_lazy_arith(::Type{Complex{T}}) where {T} = (b = _lazy_arith(T); b === nothing ? nothing : _LazyComplex(b))
_lazy_arith(::Type) = nothing

"""
    eliminate(S::SparseElimination, P; loss=false)

Results of the elimination `S` for the parameters in the columns of the matrix `P` (one column for each point), a matrix with one column
of results for each point; for a vector `P`, a vector. [`result_positions`](@ref) tells which entries they are.

Points are computed on all threads, and eight at a time for `Float64x2` to `Float64x4`, `WideFloat` and complex numbers of these types; other
number types work, but slowly. See [`eliminate_mod`](@ref) for integers modulo primes. A pivot that is zero gives `Inf` or `NaN`.

With `loss=true` the result is `(R, loss)`. `loss[j]` tells about how many bits were lost by cancellation in the pivots of point `j`: the
largest value of `log2(largest term of the sum / the sum)` among them, good to about two bits, and `Inf` if a pivot was zero or not finite. It
is a warning and not a bound of the error, since losses in one row after the other can add up, and the sums that are not pivots are not
looked at. Points with a large loss can be computed again with more digits:

    R, loss = eliminate(S, P; loss=true)                          # Wide256
    j = findall(>(60), loss)
    R[:, j] = eliminate(S, Wide512.(P[:, j]))                     # P must be good to that many digits
"""
function eliminate(S::SparseElimination, P::AbstractMatrix; loss::Bool=false)
    R = Matrix{float(eltype(P))}(undef, S.nres, size(P, 2)); loss || return eliminate!(R, S, P)
    l = Vector{Float64}(undef, size(P, 2)); eliminate!(R, S, P; loss=l), l
end
function eliminate(S::SparseElimination, p::AbstractVector; loss::Bool=false)
    P = reshape(p, :, 1); loss || return vec(eliminate(S, P))
    R, l = eliminate(S, P; loss=true); vec(R), l[1]
end

"`eliminate!(R, S, P; loss=nothing)`: [`eliminate`](@ref) with the results in `R`, and the lost bits in the vector `loss` if there is one."
function eliminate!(R::AbstractMatrix{T}, S::SparseElimination, P::AbstractMatrix; loss::Union{Nothing,AbstractVector{<:AbstractFloat}}=nothing) where {T}
    _check_points(S, P); size(R) == (S.nres, size(P, 2)) || throw(DimensionMismatch("the results need $(S.nres) × $(size(P, 2)) entries"))
    loss === nothing || axes(loss, 1) == axes(P, 2) || throw(DimensionMismatch("loss needs $(size(P, 2)) entries"))
    b = _lazy_arith(T)
    b === nothing || isempty(P) ? _eliminate_plain!(R, S, P, loss) : _late(_eliminate_lazy!, loss === nothing ? b : _LazyLoss(b), R, S, P, loss)
    R
end
_check_points(S, P) = (Base.require_one_based_indexing(P); size(P, 1) >= S.npar || throw(DimensionMismatch("$(S.npar) parameters are needed, not $(size(P, 1))")); nothing)
function _eliminate_lazy!(b::B, R::AbstractMatrix{T}, S, P, loss) where {B,T}
    put(b, work, js, note) = GC.@preserve work begin
        nv = 64_nval(b); o = pointer(work.v) + nv * (S.nval - 1)
        for k in 1:S.nres
            x = _load_val(b, o + nv * k)
            for l in 1:8; (l == 1 || js[l] != js[l-1]) && (R[k, js[l]] = _to_lane(b, x, l)); end
        end
        loss === nothing || for l in 1:8; loss[js[l]] = note[l] > _SIZE_INF ? Inf : note[l]; end
    end
    _eliminate_points(_ -> b, (k, j) -> convert(T, P[k, j])::T, put, S, size(P, 2))
end

"One point after the other in any number type."
function _eliminate_plain!(R::AbstractMatrix{T}, S::SparseElimination, P, loss) where {T}
    @_threads for j in axes(P, 2)
        w = [zero(T) for _ in 1:S.nslot]; v = [zero(T) for _ in 1:S.nval+S.nres]; lost = 0.0
        size_(x) = Float64(log2(abs(x))); big_ = loss === nothing ? Float64[] : fill(-Inf, S.nslot)        # the largest term of each sum
        add!(c, x) = (w[c] += x; loss === nothing || (big_[c] = max(big_[c], size_(x))); nothing)
        clear!(c) = (w[c] = zero(T); loss === nothing || (big_[c] = -Inf); nothing)
        for i in eachindex(S.piv)
            for k in S.eptr[i]:S.eptr[i+1]-1; add!(S.ecol[k], T(S.ecoef[k]) * convert(T, P[S.epar[k], j])); end
            for k in S.uptr[i]:S.uptr[i+1]-1
                u = S.use[k]; c = S.piv[u]; x = w[c]; clear!(c); o = S.val[u] - S.pptr[u]
                for q in S.pptr[u]:S.pptr[u+1]-1; add!(S.pcol[q], x * v[o+q]); end
            end
            s = one(T); c = S.piv[i]
            if c > 0
                loss === nothing || (l = big_[c] - size_(w[c]); lost = isfinite(l) ? max(lost, l) : Inf)
                s = -inv(w[c]); clear!(c)
            end
            o = S.val[i] - S.pptr[i]
            for q in S.pptr[i]:S.pptr[i+1]-1; v[o+q] = w[S.pcol[q]] * s; clear!(S.pcol[q]); end
            for q in S.dptr[i]:S.dptr[i+1]-1; clear!(S.dcol[q]); end
        end
        for k in 1:S.nres; R[k, j] = v[S.nval+k]; end
        loss === nothing || (loss[j] = lost)
    end
end

"""
    eliminate_mod(S::SparseElimination, P, primes) -> (R, ok)

[`eliminate`](@ref) for integers: column `j` of `P` is taken modulo `primes[j]`, a prime below 2^50 (see [`elimination_primes`](@ref)). `ok[j]`
is false if a pivot was zero modulo this prime; the results of this column are then without meaning.
"""
function eliminate_mod(S::SparseElimination, P::AbstractMatrix{<:Integer}, primes::AbstractVector{<:Integer})
    _check_points(S, P); length(primes) == size(P, 2) || throw(DimensionMismatch("$(size(P, 2)) points, but $(length(primes)) primes"))
    p = UInt64.(primes); R = Matrix{UInt64}(undef, S.nres, length(p)); ok = fill(false, length(p))
    isempty(p) || _late(_eliminate_mod!, _ifma_ok() ? _LazyMod{true} : _LazyMod{false}, R, ok, S, P, p)
    R, ok
end
function _eliminate_mod!(::Type{B}, R, ok, S, P, p) where {B<:_LazyMod}
    put(b, work, js, bad) = GC.@preserve work begin
        o = pointer(work.v) + 64(S.nval - 1)
        for k in 1:S.nres
            x = _mod_int(b, _load_val(b, o + 64k)[1])
            for l in 1:8; (l == 1 || js[l] != js[l-1]) && (R[k, js[l]] = x[l]); end
        end
        for l in 1:8; ok[js[l]] = !bad[l]; end
    end
    _eliminate_points(js -> B(ntuple(l -> p[js[l]], Val(8))), (k, j) -> UInt64(mod(P[k, j], p[j])), put, S, length(p))
end

"The `n` largest primes below 2^50, for [`eliminate_mod`](@ref)."
function elimination_primes(n::Integer)
    p = UInt64[]; q = UInt64(1) << 50 - 1
    while length(p) < n; _isprime64(q) && push!(p, q); q -= 2; end
    p
end
