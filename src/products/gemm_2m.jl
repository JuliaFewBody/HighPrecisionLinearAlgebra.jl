# Complex products as two real ones ("2M", 2026-12-25). Modulo a prime p ≡ 1 mod 4 there is an integer ι with ι² ≡ −1, so
# x + iy -> (x + ιy, x − ιy) turns complex products of residues into two independent real products: half the work of the four
# products of the parts, and as exact, since only residues are combined. The residues and the reconstruction are those of
# gemm_wide.jl; the real and imaginary parts of a row of A or a column of B share one scale.

struct _Crt2M
    cp::_CrtParams
    iota::Vector{Float64}       # ι, symmetric
    half::Vector{Float64}       # 1/2 and 1/(2ι) mod p, symmetric
    halfi::Vector{Float64}
end
const _CRT2M_CACHE = Dict{Tuple{Int,Int},_Crt2M}()
"Constants for `bits` bits and complex inner products of length ≤ K (2K real terms)."
function _crt_2m(bits::Int, K::Int)
    K2 = nextpow(2, max(2K, 128))
    lock(_CRTP_LOCK) do
        get!(_CRT2M_CACHE, (bits, K2)) do
            lk, B, Blo, bp = _crt_layout(bits, K2, 0, bits); ps = Int[]; lg = 0.0; c = 2^bp - 3        # ≡ 1 mod 4
            while lg < B + Blo + lk + 3; _isprime_td(c) && (push!(ps, c); lg += log2(c)); c -= 4; end
            sym(r, p) = (r = mod(r, p); Float64(r > p ÷ 2 ? r - p : r))
            io = map(ps) do p                          # a^((p-1)/4) for the first a that is no square
                a = 2; while powermod(a, (p - 1) ÷ 2, p) == 1; a += 1; end
                powermod(a, (p - 1) ÷ 4, p)
            end
            _Crt2M(_CrtParams(bits, K2; moduli=ps), sym.(io, ps), sym.((ps .+ 1) .÷ 2, ps), sym.(invmod.(2 .* io, ps), ps))
        end
    end
end

"F[1:K, i, m], F[K+1:2K, i, m]: residues of x and y -> x + ιy and x − ιy."
function _2m_split!(F, K::Int, n::Int, c::_Crt2M)
    _foreach_chunk(1:n*length(c.iota)) do qs
        @inbounds for q in qs
            m, i = divrem(q - 1, n) .+ 1; p = c.cp.p[m]; pinv = c.cp.pinv[m]; io = c.iota[m]
            @simd ivdep for k in 1:K
                x = F[k, i, m]; y = io * F[K+k, i, m]
                a = x + y; b = x - y                               # below 2^47: exact
                a = muladd(-round(a * pinv), p, a); b = muladd(-round(b * pinv), p, b)
                F[k, i, m] = a; F[K+k, i, m] = b
            end
        end
    end
end
"G, H: the products of the parts x + ιy and x − ιy -> residues of the real and imaginary part (multiples of p allowed)."
function _2m_join!(G, H, M::Int, n::Int, c::_Crt2M)
    _foreach_chunk(1:n*length(c.iota)) do qs
        @inbounds for q in qs
            m, j = divrem(q - 1, n) .+ 1; p = c.cp.p[m]; pinv = c.cp.pinv[m]; h = c.half[m]; hi = c.halfi[m]
            @simd ivdep for i in 1:M
                a = G[i, j, m]; b = H[i, j, m]
                a = muladd(-round(a * pinv), p, a); b = muladd(-round(b * pinv), p, b)
                G[i, j, m] = (a + b) * h; H[i, j, m] = (a - b) * hi
            end
        end
    end
end

"Whether `_gemm_2m!` can take the product (AVX-512 without IFMA, or another CPU on the dgemm path)."
_2m_ok(::Type{T}, bits::Int) where {T} = _CX_2M[] && _auto_backend() === :blas && T <: _WideElem && _WIDE_GEMM[] && _wide_size(bits) !== nothing
const _CX_2M = Ref(true)

"C = [Re, Im] (M × 2N) ± the complex product of A = [Re, Im] (M × 2K) and B = [Re, Im] (K × 2N)."
_gemm_2m!(C::Matrix, A::Matrix, B::Matrix, sub::Bool) = _gemm_2m!(C, A, B, sub, Val(_WIDE_SIZES[_wide_size(_nbits(C))]))
function _gemm_2m!(C::Matrix, A::Matrix, B::Matrix, sub::Bool, ::Val{D}) where {D}
    M = size(C, 1); N = size(C, 2) ÷ 2; K = size(B, 1); nt = Threads.nthreads()
    c = _crt_2m(_nbits(C), K); nm = length(c.cp.p); head = 2 + ndigits(2K; base=2); w = _wide_crt(Val(D), c.cp, 1, head)
    wc = min(128, 8cld(N, 8)); Mp = 8cld(M, 8); bufs = [zeros(8 * (nm * 16 + D + 3)) for _ in 1:nt]
    eA = zeros(Int, M); eB = zeros(Int, wc)
    _with_work(_work_size(2K, Mp, nm) + _work_size(2K, wc, nm) + 2_work_size(Mp, wc, nm)) do work
        o = Ref(0); FA = _take!(work, o, Float64, 2K, Mp, nm); FB = _take!(work, o, Float64, 2K, wc, nm)
        G, H = (_take!(work, o, Float64, Mp, wc, nm) for _ in 1:2)
        _with_blas_threads(1) do
            GC.@preserve A _row_scales!(eA, (i, k) -> _el(A, i, k), 1:M, 2K, 0)
            _wide_gres!(FA, eA, _WideRows(A), M, 2K, w, bufs)
            _2m_split!(FA, K, M, c)
            rbs = collect(Iterators.partition(1:Mp, 8cld(Mp, 8 * _gemm_split(2nm, nt, Mp))))
            for j0 in 0:wc:N-1
                nc = min(wc, N - j0)
                GC.@preserve B _row_scales!(eB, (j, k) -> k <= K ? _el(B, k, j0 + j) : _el(B, k - K, N + j0 + j), 1:nc, 2K, 0)
                _wide_gres!(FB, eB, _Wide2MCols(B, j0, K, N), nc, 2K, w, bufs)
                _2m_split!(FB, K, nc, c)
                @sync for m in 1:nm, rb in rbs, (X, ks) in ((G, 1:K), (H, K+1:2K))
                    Threads.@spawn _residue_gemm!(view(X, rb, 1:nc, m), view(FA, ks, rb, m), view(FB, ks, 1:nc, m))
                end
                _2m_join!(G, H, M, nc, c)
                _wide_grecon!(C, G, eA, eB, j0, nc, sub, head, w, bufs, nothing)
                _wide_grecon!(C, H, eA, eB, N + j0, nc, sub, head, w, bufs, nothing)
            end
        end
    end
    C
end
"Column j0 + i of [Re B; Im B], given B = [Re B, Im B]."
struct _Wide2MCols{X}; A::X; j0::Int; K::Int; N::Int; end
@inline _at(r::_Wide2MCols, i, k) = k <= r.K ? _el(r.A, k, r.j0 + i) : _el(r.A, k - r.K, r.N + r.j0 + i)
