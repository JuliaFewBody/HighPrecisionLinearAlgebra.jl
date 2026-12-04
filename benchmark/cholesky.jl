# Cholesky timings: julia -t 8 --project=. benchmark/cholesky.jl M[,M2,…] TYPE METHOD...
#   TYPE   = bf256 | bf320 (BigFloat, 256 or 320 bits) | x4 (Float64x4)
#   METHOD = stdlib (LinearAlgebra.cholesky!, generic, one thread) | elementwise (chol_lower!, unblocked, threaded)
#            | right (chol_lower_ozaki!) | left (chol_lower_crt_left!, IFMA if available)
#            | left_dgemm (chol_lower_crt_left!(A; ifma=false))
# Prints one line per method: M, type, method, threads, seconds (best of REPS runs) and, for the left-looking
# methods, the seconds per phase (`times` keyword). The matrix is S = XᵀX/M + I with random X.
using HighPrecisionLinearAlgebra, MultiFloats, LinearAlgebra, Printf

Ms = parse.(Int, split(ARGS[1], ",")); typ = ARGS[2]; methods = ARGS[3:end]
reps = parse(Int, get(ENV, "REPS", "1"))
U = startswith(typ, "bf") ? (setprecision(BigFloat, parse(Int, typ[3:end])); BigFloat) : typ == "x4" ? Float64x4 : error("type $typ")
run(m, A; times=nothing) = m == "stdlib" ? issuccess(cholesky!(Hermitian(A, :L))) : m == "elementwise" ? chol_lower!(A) : m == "right" ? chol_lower_ozaki!(A) :
                           m == "left" ? chol_lower_crt_left!(A; times) : m == "left_dgemm" ? chol_lower_crt_left!(A; ifma=false, times) :
                           error("method $m")
for M in Ms
    X = U.(randn(M, M))
    S = fresh(mul_ozaki(Matrix(transpose(X)), X) ./ M + I)
    for m in methods
        run(m, fresh(S[1:min(M, 300), 1:min(M, 300)]))                 # compile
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
