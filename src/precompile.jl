# Precompile workload (plan D2, 2026-12-11 21:58): run the main entry points on small matrices while the package image
# is generated, so that their native code is stored in it. Without it the first call of each takes 0.7–2 s of compilation
# (Float64x2, n = 64, Apple M6). The sizes include 300 so that the left-looking LU and QR paths (from 256 columns) and the
# SME products are compiled as well.
#
# State that `has_sme()` and `has_ifma()` set while the workload runs (the loaded kernel library and its function
# pointers) must not survive in the image: `_reset_runtime_state!` (src/products/matmul.jl) clears it at the end of the
# workload and again in `__init__`.

# The calls go through `_precompile_calls`, whose argument types are known: the image keeps only the code reached by
# inference from the package's own methods, so LinearAlgebra's `\`, `factorize` and `lu` for these element types were
# compiled but not kept when the workload called them in a loop over the types (first `A \ b` still 0.37 s for
# Float64x2, 1.7 s for Float64x3; 2026-12-12).
function _precompile_calls(A::Matrix{T}, B::Matrix{T}, chol::Bool) where {T}
    n = size(A, 1); b = B[:, 1]
    mul_ozaki(A, B); A * B; A * b
    lu_ozaki!(fresh(A)); qr_ozaki!(fresh(A)); A \ b; A \ B
    if chol
        S = A' * A; for i in 1:n; S[i, i] += n; end
        cholesky(Symmetric(S)); n <= 64 && (eigen(Symmetric(S)); svd(A); A[:, 1:n÷2] \ b; eigen(A))
        chol_lower_crt_left!(S)
    end
    nothing
end

# Cholesky on the digits of WideFloats.jl: one method instance per size
function _precompile_wide(::Val{D}) where {D}
    S = [WideFloat{D}(i == j ? 105 : 1 / (i + j)) for i in 1:104, j in 1:104]
    _wide_default(S) || return nothing
    cholesky(Symmetric(S)); chol_lower_crt_left!(setprecision(() -> SymPacked(BigFloat.(S)), BigFloat, precision(WideFloat{D})))
    nothing
end

function _precompile_workload()
    for T in (Float64x2, Float64x4), n in (64, 300)
        _precompile_calls(T.(rand(n, n) .- 0.5), T.(rand(n, n) .- 0.5), true)
    end
    _precompile_calls(Float64x3.(rand(64, 64) .- 0.5), Float64x3.(rand(64, 64) .- 0.5), true)
    _precompile_calls(BigFloat.(rand(64, 64) .- 0.5), BigFloat.(rand(64, 64) .- 0.5), false)
    _precompile_wide.(Val.(_WIDE_SIZES))
    nothing
end

if ccall(:jl_generating_output, Cint, ()) == 1
    try
        _precompile_workload()
    catch err                                  # a failing path is only left uncompiled; loading must not fail
        @warn "HighPrecisionLinearAlgebra: precompile workload failed" exception = err
    finally
        _reset_runtime_state!()
    end
end
