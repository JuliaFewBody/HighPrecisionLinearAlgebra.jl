# Int8 residue products of Ozaki scheme II on an NVIDIA GPU: `gemm_ozaki!(C, A, B; backend=:int8_cuda)` after `using CUDA`.
#
# NOT RUN ON A GPU. This file was written on a Mac without an NVIDIA GPU and without CUDA.jl installed: it has never been
# loaded by Julia's package manager, compiled against CUDA.jl or executed on a GPU, and there are no measured GPU times
# for it. What is verified on the CPU (test/int8.jl): the driver `_gemm_ozaki_int8!` with the CPU products
# (`backend=:int8`, the same bits as `backend=:blas`), and this file's Julia code run against a CPU mock of the three
# CUDA.jl calls it makes (`CuArray`, `cuBLAS.gemm_strided_batched!`, `copyto!`) as their documentation describes them.
# Whether cuBLAS accepts these calls (types, views, sizes) is untested.
#
# Only the product step runs on the GPU (src/ozaki/int8.jl does the rest on the CPU): the Int8 residues of A (once) and
# of each block of columns of B are uploaded, cuBLAS multiplies them for all slices (one per modulus ≤ 256, three per wide prime of the mixed CRT) in one strided batched gemm
# (cublasGemmStridedBatchedEx: CUDA_R_8I inputs, CUDA_R_32I output, CUBLAS_COMPUTE_32I; A transposed, B not, the "TN"
# layout of the Int8 tensor-core kernels), and the Int32 sums are downloaded for the reconstruction on the CPU.
# The driver pads K, M and the columns with zero residues to multiples of 4 (CUDA.jl chooses CUBLAS_COMPUTE_32I for
# Int8 × Int8 → Int32 only then; compute capability ≥ 6.1) and keeps every K chunk ≤ 131068 terms (sums < 2^31).
# Written for CUDA.jl 6 (cuBLAS as `CUDA.cuBLAS`; the mixed-type `gemm_strided_batched!`).
module HighPrecisionLinearAlgebraCUDAExt

using HighPrecisionLinearAlgebra
using CUDA

const HP = HighPrecisionLinearAlgebra

HP._int8_device_ok(::Val{:cuda}) = CUDA.functional()

HP._int8_device_array(::Val{:cuda}, X::Array{Int8,3}) = CuArray(X)

"""
G[:, :, m] = A8[kr, :, m]ᵀ B8[kr, :, m] (Int32) for all slices m in one cuBLAS strided batched Int8 gemm on the device,
then copied into the host array G. kr is the whole of K except when K is split (length(kr) ≡ 0 mod 4 either way).
"""
function HP._int8_gemm!(::Val{:cuda}, G::Array{Int32,3}, dA::CuArray{Int8,3}, dB::CuArray{Int8,3}, kr::UnitRange{Int})
    a = kr == axes(dA, 1) ? dA : view(dA, kr, :, :)      # views of the leading dimension: lda stays Kp
    b = kr == axes(dB, 1) ? dB : view(dB, kr, :, :)
    dG = CuArray{Int32}(undef, size(G))
    CUDA.cuBLAS.gemm_strided_batched!('T', 'N', Int32(1), a, b, Int32(0), dG)
    copyto!(G, dG)                                       # waits for the gemm
end

end
