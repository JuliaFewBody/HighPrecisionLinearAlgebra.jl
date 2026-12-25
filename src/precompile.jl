# Precompile workload: run the main entry points on small matrices while the package image is generated, so that their native code
# is stored in it.
#
# State that `has_sme()` and `has_ifma()` set while the workload runs (the loaded kernel library and its function
# pointers) must not survive in the image: `_reset_runtime_state!` (src/products/matmul.jl) clears it at the end of the
# workload and again in `__init__`.

# Every type costs 10 to 30 s for each group of functions, so only the common ones are here: all of them for Wide256 (and with it most of
# the code for BigFloat matrices), the products and factorizations for Wide512, some for Float64x2 and Float64x4.
# The argument types are known in these calls: the image keeps only the code reached by inference from the package's own methods.
function _precompile_calls(A::Matrix{T}, S::Matrix{T}) where {T}
    A * A; lu(A); cholesky(Symmetric(S))
    nothing
end
function _precompile_solves(A::Matrix{T}, S::Matrix{T}) where {T}
    A * A[:, 1]; A \ A[:, 1]; A \ A; qr(A); eigen(Symmetric(S))
    nothing
end
function _precompile_matrices(::Type{T}) where {T}
    n = 104                                    # above the smallest sizes of the paths on the digits of WideFloats.jl
    [T(i == j ? 1 : 1 / (3i + j)) for i in 1:n, j in 1:n], [T(i == j ? n : 1 / (i + j)) for i in 1:n, j in 1:n]
end

function _precompile_workload()
    _precompile_calls(_precompile_matrices(WideFloat{6})...); _precompile_calls(_precompile_matrices(WideFloat{11})...)
    _precompile_solves(_precompile_matrices(WideFloat{6})...)
    _precompile_calls(_precompile_matrices(Float64x2)...); _precompile_calls(_precompile_matrices(Float64x4)...)
    nothing
end

if ccall(:jl_generating_output, Cint, ()) == 1
    # Julia writes the native code with many threads, each of which holds a copy of all of it: 57 GB with 32 CPUs, 7 GB with 4 threads
    haskey(ENV, "JULIA_IMAGE_THREADS") || (ENV["JULIA_IMAGE_THREADS"] = string(clamp(Sys.CPU_THREADS ÷ 2, 1, 4)))
    try
        _precompile_workload()
    catch err                                  # a failing path is only left uncompiled; loading must not fail
        @warn "HighPrecisionLinearAlgebra: precompile workload failed" exception = err
    finally
        _reset_runtime_state!()
    end
end
