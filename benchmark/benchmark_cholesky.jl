# Cholesky timings: julia -t 8 --project=. benchmark/benchmark_cholesky.jl M[,M2,…] TYPE METHOD...
#   TYPE   = bfN (BigFloat with N bits, e.g. bf320) | xN (Float64xN, N = 1…4)
#   METHOD = stdlib (LinearAlgebra.cholesky!, generic, one thread) | elementwise (chol_lower!, unblocked, threaded)
#            | right (chol_lower_ozaki!) | left (chol_lower_crt_left!, IFMA if available)
#            | left_dgemm (chol_lower_crt_left!(A; ifma=false))
# Prints one line per method: M, type, method, threads, seconds (best of REPS runs) and, for the left-looking
# methods, the seconds per phase (`times` keyword). The matrix is S = 2I + R with R symmetric, uniform in (−1, 1)/M
# (positive definite since every row of R sums to less than 1 in absolute value; built in O(M²) time).
using HighPrecisionLinearAlgebra, MultiFloats, LinearAlgebra, Printf

Ms = parse.(Int, split(ARGS[1], ",")); typ = ARGS[2]; methods = ARGS[3:end]
reps = parse(Int, get(ENV, "REPS", "1"))
U = startswith(typ, "bf") ? (setprecision(BigFloat, parse(Int, typ[3:end])); BigFloat) :
    startswith(typ, "x") ? MultiFloat{Float64,parse(Int, typ[2:end])} : error("type $typ")
run(m, A; times=nothing) = m == "stdlib" ? issuccess(cholesky!(Hermitian(A, :L))) : m == "elementwise" ? chol_lower!(A) : m == "right" ? chol_lower_ozaki!(A) :
                           m == "left" ? chol_lower_crt_left!(A; times) : m == "left_dgemm" ? chol_lower_crt_left!(A; ifma=false, times) :
                           error("method $m")
for M in Ms
    S = Matrix{U}(undef, M, M)
    Threads.@threads for j in 1:M
        for i in j:M
            v = i == j ? U(2) : U(2rand(BigFloat) - 1) / M; S[i, j] = v; i == j || (S[j, i] = U(v))   # full precision
        end
    end
    for m in methods
        run(m, fresh(S[1:min(M, 300), 1:min(M, 300)]); times=startswith(m, "left") ? Dict{Symbol,Float64}() : nothing)   # compile
        best = Inf; ph = nothing
        for _ in 1:reps
            A = fresh(S); GC.gc()
            times = Dict{Symbol,Float64}()
            t = @elapsed (ok = run(m, A; times=startswith(m, "left") ? times : nothing))
            ok || error("not positive definite")
            t < best && (best = t; ph = times)
        end
        @printf("RESULT M=%d type=%s method=%s threads=%d seconds=%.4g", M, typ, m, Threads.nthreads(), best)
        for (k, v) in sort(collect(ph); by=first); @printf(" %s=%.4g", k, v); end
        println(); flush(stdout)
    end
end
