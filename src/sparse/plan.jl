# Elimination of a sparse matrix whose nonzero positions stay the same while the numbers change.
#
# The order of all steps is fixed once, in a `SparseElimination`. Everything that depends on the positions only is done here: groups of
# independent rows (their pivots are inverted together), places for the columns and for the finished rows that are used again as soon
# as they are free, and the lists of columns to clear. The arithmetic is in kernels.jl and eliminate.jl.
const _PIVOT_GROUP = 16
const _VALUE_LAG = 8                       # groups: a finished row keeps its places this much longer than needed, for threads that are ahead

"""
    SparseElimination(ncols, rowptr, cols, pivots; par, coef, sample)
    SparseElimination(ncols, rowptr, cols, pivots, useptr, use, patptr, pat; par, coef)

Steps of a Gaussian elimination by rows, for many sparse matrices with nonzeros at the same places. Row `i` has its entries at
`k = rowptr[i]:rowptr[i+1]-1`, in the columns `cols[k]`, with the values `coef[k] * p[par[k]]`, where `p` are the parameters given to
[`eliminate`](@ref) (by default `par = 1:length(cols)` and `coef` = 1: the parameters are the entries). Entries at the same place add up.

`pivots[i]` is the column that row `i` eliminates from all later rows. It is 0 in the last rows, whose remaining entries are the result:
with the pivots of A in `[A B; C D]` this is the Schur complement D - C A⁻¹ B. Pivots are not chosen here, and must not become zero.

The second form replays a recorded elimination: row `i` uses the rows `use[useptr[i]:useptr[i+1]-1]`, in this order, and keeps the
columns `pat[patptr[i]:patptr[i+1]-1]` (without its pivot; in the result rows, the results in this order). Columns that are filled and not
listed are known to cancel. The first form finds these lists by an elimination modulo a prime, with random integers as parameters. If the
parameters are related to each other (as p[2] = -p[1]), give integers with the same relations as `sample`: more entries may cancel then.

`result_positions(S)` lists the row and the column of each result.
"""
struct SparseElimination
    npar::Int
    nrow::Int                   # rows with a pivot
    nslot::Int                  # places for columns
    nval::Int                   # places for entries of finished rows; the results follow
    nres::Int
    order::Vector{Int}          # the rows of the matrix in the order in which they are eliminated
    group::Vector{Int}          # rows group[g]:group[g+1]-1 do not use each other
    eptr::Vector{Int}
    ecol::Vector{Int32}
    epar::Vector{Int32}
    ecoef::Vector{Float64}
    uptr::Vector{Int}
    use::Vector{Int32}
    piv::Vector{Int32}
    pptr::Vector{Int}
    pcol::Vector{Int32}
    val::Vector{Int}            # place of the first entry of each row
    dptr::Vector{Int}
    dcol::Vector{Int32}         # columns to clear after each row, besides its pivot and its pattern
    ops::Int
    maxuse::Int
    resrow::Vector{Int}
    rescol::Vector{Int}
end
Base.show(io::IO, S::SparseElimination) =
    print(io, "SparseElimination(", S.nrow, " pivots, ", S.nres, " results, ", S.ops, " multiply-adds)")
result_positions(S::SparseElimination) = (S.resrow, S.rescol)

function SparseElimination(ncols::Integer, rowptr::AbstractVector{<:Integer}, cols::AbstractVector{<:Integer}, pivots::AbstractVector{<:Integer};
                           par=1:length(cols), coef=ones(length(cols)), keep::Bool=false, sample=rand(1:Int64(_P61)-1, maximum(par; init=0)))
    _check_rows(ncols, rowptr, cols, pivots, par, coef)
    length(sample) >= maximum(par; init=0) || throw(DimensionMismatch("sample has fewer than $(maximum(par)) parameters"))
    SparseElimination(ncols, rowptr, cols, pivots, _symbolic_elimination(Int(ncols), rowptr, cols, pivots, par, coef, sample)...; par, coef, keep)
end

function SparseElimination(ncols::Integer, rowptr::AbstractVector{<:Integer}, cols::AbstractVector{<:Integer}, pivots::AbstractVector{<:Integer},
                           useptr::AbstractVector{<:Integer}, use::AbstractVector{<:Integer}, patptr::AbstractVector{<:Integer}, pat::AbstractVector{<:Integer};
                           par=1:length(cols), coef=ones(length(cols)), keep::Bool=false)
    n = _check_rows(ncols, rowptr, cols, pivots, par, coef); m = length(pivots)
    _check_ptr(useptr, m, length(use), "use"); _check_ptr(patptr, m, length(pat), "pat")
    all(c -> 1 <= c <= ncols, pat) || throw(ArgumentError("a column of pat is not in 1:$ncols"))
    for i in 1:m, k in useptr[i]:useptr[i+1]-1
        1 <= use[k] <= n && use[k] < i || throw(ArgumentError("row $i uses row $(use[k]), which is not an earlier row with a pivot"))
    end
    order, group = _independent_groups(n, m, useptr, use)
    new = invperm(order)
    eptr, (ecol, epar, ecoef) = _permute_lists(order, rowptr, Int32.(cols), Int32.(par), Float64.(coef))
    uptr, (us,) = _permute_lists(order, useptr, Int32[new[u] for u in use])
    pptr, (pcol,) = _permute_lists(order, patptr, Int32.(pat))
    piv = Int32.(pivots[order])
    dptr, dcol = _cancelled_columns(Int(ncols), eptr, ecol, uptr, us, piv, pptr, pcol)
    resrow = Int[i for i in n+1:m for _ in patptr[i]:patptr[i+1]-1]; rescol = Int.(pat[patptr[n+1]:end])
    ops = sum(u -> pptr[u+1] - pptr[u], us; init=0); maxuse = maximum(diff(uptr); init=0)
    nslot = _assign_columns!(Int(ncols), ecol, piv, pcol, dcol, eptr, uptr, us, pptr, dptr)
    val, nval = keep ? (pptr[1:m], pptr[n+1] - 1) : _assign_values(n, m, group, uptr, us, pptr)      # keep: for a back substitution
    SparseElimination(maximum(par; init=0), n, nslot, nval, length(rescol), order, group, eptr, ecol, epar, ecoef, uptr, us, piv, pptr, pcol, val, dptr, dcol, ops, maxuse, resrow, rescol)
end

function _check_ptr(ptr, m, len, name)
    length(ptr) == m + 1 && ptr[1] == 1 && ptr[end] == len + 1 && issorted(ptr) || throw(ArgumentError("the row pointers of $name do not fit $m rows and $len entries"))
    nothing
end
"Checks of the matrix; the number of rows with a pivot."
function _check_rows(ncols, rowptr, cols, pivots, par, coef)
    m = length(pivots); _check_ptr(rowptr, m, length(cols), "cols")
    length(par) == length(coef) == length(cols) || throw(DimensionMismatch("cols, par and coef have different lengths"))
    all(c -> 1 <= c <= ncols, cols) || throw(ArgumentError("a column is not in 1:$ncols"))
    all(>=(1), par) || throw(ArgumentError("parameters are counted from 1"))
    all(c -> isinteger(c) && abs(c) < 2.0^50, coef) || throw(ArgumentError("coef must hold integers below 2^50"))
    n = something(findfirst(iszero, pivots), m + 1) - 1
    all(iszero, @view pivots[n+1:end]) || throw(ArgumentError("rows with a pivot must come before the result rows"))
    all(c -> 1 <= c <= ncols, @view pivots[1:n]) && allunique(@view pivots[1:n]) || throw(ArgumentError("pivots must be different columns in 1:$ncols"))
    n
end

const _P61 = UInt64(2)^61 - 1
@inline _mod61(x::UInt64) = (y = (x & _P61) + (x >> 61); y >= _P61 ? y - _P61 : y)
@inline _mul61(a::UInt64, b::UInt64) = (w = widemul(a, b); _mod61((w % UInt64 & _P61) + (w >> 61) % UInt64))

"""
Rows used by each row and the columns it keeps, found by an elimination modulo 2^61 - 1 with the parameters `sample`: entries that cancel
for every value of the parameters are left out (an entry that is zero by chance has a probability of 2^-61). Pivot rows are used in ascending order.
"""
function _symbolic_elimination(ncols, rowptr, cols, pivots, par, coef, sample)
    m = length(pivots); rowof = zeros(Int, ncols); mark = zeros(Int, ncols); w = zeros(UInt64, ncols)
    p = UInt64[mod(x, _P61) for x in sample]; useptr = [1]; use = Int32[]; patptr = [1]; pat = Int32[]; val = UInt64[]
    rows = BitSet(); keep = Int32[]
    for i in 1:m
        empty!(rows); empty!(keep)
        fill_in(c) = mark[c] == i || (mark[c] = i; rowof[c] > 0 ? push!(rows, rowof[c]) : push!(keep, c); nothing)
        for k in rowptr[i]:rowptr[i+1]-1
            c = cols[k]; fill_in(c); w[c] = _mod61(w[c] + _mul61(UInt64(mod(Int64(coef[k]), Int64(_P61))), p[par[k]]))
        end
        while !isempty(rows)                                    # a row fills only columns whose pivot rows come later, or none
            u = popfirst!(rows); c = pivots[u]; x = w[c]; w[c] = 0
            x == 0 && continue
            push!(use, u)
            for q in patptr[u]:patptr[u+1]-1; j = pat[q]; fill_in(j); w[j] = _mod61(w[j] + _mul61(x, val[q])); end
        end
        push!(useptr, length(use) + 1); filter!(c -> w[c] != 0, keep); s = UInt64(1); c = pivots[i]
        if c > 0
            w[c] != 0 && rowof[c] == 0 || throw(ArgumentError("the pivot of row $i, in column $c, is zero"))
            s = _P61 - UInt64(invmod(Int128(w[c]), Int128(_P61))); w[c] = 0; filter!(!=(c), keep); rowof[c] = i
        end
        for c in sort!(keep); push!(pat, c); push!(val, _mul61(w[c], s)); w[c] = 0; end
        push!(patptr, length(pat) + 1)
    end
    useptr, use, patptr, pat
end

"Order of the rows in groups that do not use each other, near the given order so that rows are used soon after they are made."
function _independent_groups(n, m, useptr, use)
    left = zeros(Int, n); users = [Int32[] for _ in 1:n]
    for i in 1:n, k in useptr[i]:useptr[i+1]-1; push!(users[use[k]], i); left[i] += 1; end
    ready = BitSet(i for i in 1:n if left[i] == 0); order = Int[]; group = [1]; sizehint!(order, m)
    while !isempty(ready)
        first_ = length(order) + 1
        for _ in 1:min(_PIVOT_GROUP, length(ready)); push!(order, popfirst!(ready)); end
        for k in first_:length(order), y in users[order[k]]; (left[y] -= 1) == 0 && push!(ready, y); end
        push!(group, length(order) + 1)
    end
    append!(order, n+1:m), group
end

function _permute_lists(order, ptr, lists...)
    p = [1]; sizehint!(p, length(order) + 1); out = map(a -> similar(a, 0), lists)
    for i in order
        r = ptr[i]:ptr[i+1]-1
        for (o, a) in zip(out, lists); append!(o, @view a[r]); end
        push!(p, p[end] + length(r))
    end
    p, out
end

function _cancelled_columns(ncols, eptr, ecol, uptr, use, piv, pptr, pcol)
    state = zeros(Int, ncols); dptr = [1]; dcol = Int32[]       # state[c] = i: filled in row i, -i: accounted for
    for i in eachindex(piv)
        hit = Int32[]
        fill_in(c) = abs(state[c]) == i ? (state[c] = i) : (state[c] = i; push!(hit, c))
        for k in eptr[i]:eptr[i+1]-1; fill_in(ecol[k]); end
        for k in uptr[i]:uptr[i+1]-1
            u = use[k]; state[piv[u]] == i || throw(ArgumentError("a row uses a pivot row, but has no entry in its pivot column"))
            for q in pptr[u]:pptr[u+1]-1; fill_in(pcol[q]); end
            state[piv[u]] = -i
        end
        for q in pptr[i]:pptr[i+1]-1
            c = pcol[q]; state[c] == i || throw(ArgumentError("a row keeps a column that is empty or listed twice")); state[c] = -i
        end
        piv[i] > 0 && (state[piv[i]] == i || throw(ArgumentError("a row has no entry in its pivot column")); state[piv[i]] = -i)
        append!(dcol, c for c in hit if state[c] == i); push!(dptr, length(dcol) + 1)
    end
    dptr, dcol
end

"Replace columns by places in the working memory; a place is free again after the last row that fills its column."
function _assign_columns!(ncols, ecol, piv, pcol, dcol, eptr, uptr, use, pptr, dptr)
    last_ = zeros(Int, ncols); m = length(piv)
    touched(f, i) = begin
        for k in eptr[i]:eptr[i+1]-1; f(ecol[k]); end
        for k in uptr[i]:uptr[i+1]-1, q in pptr[use[k]]:pptr[use[k]+1]-1; f(pcol[q]); end
    end
    for i in 1:m; touched(c -> last_[c] = i, i); end
    ends = [Int32[] for _ in 1:m]; for c in 1:ncols; last_[c] > 0 && push!(ends[last_[c]], c); end
    slot = zeros(Int32, ncols); free = Int32[]; n = 0
    for i in 1:m
        touched(c -> (slot[c] == 0 && (slot[c] = isempty(free) ? (n += 1) : pop!(free)); nothing), i)
        for c in ends[i]; push!(free, slot[c]); end
    end
    for a in (ecol, pcol, dcol), k in eachindex(a); a[k] = slot[a[k]]; end
    for i in 1:m; piv[i] > 0 && (piv[i] = slot[piv[i]]); end
    n
end

"Place of the first entry of each row, and the number of places. A row's places are free again `lag` groups after the last one that uses it."
function _assign_values(n, m, group, uptr, use, pptr; lag=_VALUE_LAG)
    ng = length(group) - 1; groupof = zeros(Int, n); for g in 1:ng, i in group[g]:group[g+1]-1; groupof[i] = g; end
    last_ = copy(groupof)
    for i in 1:m, k in uptr[i]:uptr[i+1]-1; last_[use[k]] = max(last_[use[k]], i <= n ? groupof[i] : ng + 1); end
    ends = [Int[] for _ in 1:ng+1]; for i in 1:n; last_[i] + lag <= ng && push!(ends[last_[i]+lag], i); end
    val = zeros(Int, m); lo = Int[]; len = Int[]; top = 0       # free pieces in ascending order
    for g in 1:ng
        for i in group[g]:group[g+1]-1
            l = pptr[i+1] - pptr[i]; l == 0 && (val[i] = 1; continue)
            k = findfirst(>=(l), len)
            if k === nothing; val[i] = top + 1; top += l
            else val[i] = lo[k]; lo[k] += l; len[k] -= l; len[k] == 0 && (deleteat!(lo, k); deleteat!(len, k)); end
        end
        for i in ends[g]
            l = pptr[i+1] - pptr[i]; l == 0 && continue
            k = searchsortedfirst(lo, val[i]); insert!(lo, k, val[i]); insert!(len, k, l)
            k < length(lo) && lo[k] + len[k] == lo[k+1] && (len[k] += len[k+1]; deleteat!(lo, k + 1); deleteat!(len, k + 1))
            k > 1 && lo[k-1] + len[k-1] == lo[k] && (len[k-1] += len[k]; deleteat!(lo, k); deleteat!(len, k))
        end
    end
    for i in n+1:m; val[i] = top + 1 + pptr[i] - pptr[n+1]; end
    val, top
end
