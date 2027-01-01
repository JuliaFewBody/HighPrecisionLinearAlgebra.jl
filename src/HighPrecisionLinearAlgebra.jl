"""
    HighPrecisionLinearAlgebra

Parallel dense linear algebra in extended precision (`BigFloat`, MultiFloats' `Float64x2`/`Float64x4`).
Matrix products, Cholesky, LU, QR and triangular solves put their cubic work into Ozaki-scheme products (exact Float64
dgemms of integer residues modulo primes); eigen- and singular value decompositions refine Float64 LAPACK results by
Ogita–Aishima iterations. Extended-precision inner loops use in-place MPFR operations that do not allocate.

- Products: `A * B` and `mul!(C, A, B, α, β)` use the Ozaki scheme for MultiFloat and BigFloat matrices (`set_matmul!`,
  `matmul_method`), also with `Symmetric`/triangular factors, and `A * x`, `mul!(y, A, x, α, β)` a threaded plain product, `A \\ B` and `ldiv!` for triangular A recursive block solves; `gemm_ozaki!` (Ozaki II, SME/IFMA/BLAS residue products), `gemm_ozaki1!` (Ozaki I), `mul_ozaki`, `gemm_mt!`
- Cholesky: `chol_lower!`, `chol_lower_persist!`, `chol_lower_ozaki!`, `chol_lower_crt_left!`, `chol_lower_ozaki_ooc!`;
  solves `llt_solve!`, `lt_solve!`, `ltri_solve!`, `trsm_lower_ozaki!`
- LU, QR and inverse: `lu_ozaki!`, `lu_solve!`, `inv_ozaki`, `trsm_lower_unit!`, `trsm_upper!`, `qr_ozaki!`, `qr_mulQ!`, `qr_Q`
- Complex matrices (`Complex{Float64x4}`, `Complex{BigFloat}`, `Complex{Wide256}`, …): `A * B`, `mul!`, `gemm_ozaki!`, `lu`, `lu_ozaki!`, `lu_solve!`, `A \\ B`
- Eigenvalues: `eigen_refine`, `lowest_eig_si` (lowest pair of H x = E S x by shifted inverse iteration), `eigen_mt`, `eigen_proj`
- Singular values: `svd_refine`
- Sparse matrices with fixed nonzero positions: `SparseElimination`, `eliminate`, `eliminate_mod`, `SparseSolver`, `sparse_solve`
- Storage: `SymPacked` (packed symmetric BigFloat, about 1/3 of the memory, optionally on disk: `spill!`), `WidePacked` (the same for WideFloat), `PackedMatrix`
- In-place MPFR operations: `mpfr_add!`, `mpfr_mul!`, `mpfr_fma!`, …
"""
module HighPrecisionLinearAlgebra
using GenericLinearAlgebra: GenericLinearAlgebra, EigenQ, SymmetricTridiagonalFactorization, symtri!
using LinearAlgebra
using LinearAlgebra: givensAlgorithm
using Mmap
using MultiFloats
using Printf
using Serialization
using Serialization: AbstractSerializer
using SIMD: Vec, vload, vstore, vifelse, shufflevector
using WideFloats: WideFloats, WideFloat, WideVec

# Layers: each file uses only names defined in itself or in files included before it.
# core: element types, threads, storage (RAM and disk)
include("core/numbers.jl")
include("core/threads.jl")
include("core/fileio.jl")
include("core/storage.jl")
include("core/disk.jl")
# ozaki: the parts of the Ozaki scheme II (residues → products → reconstruction; IFMA kernels)
include("ozaki/residues.jl")
include("ozaki/residue_products.jl")
include("ozaki/reconstruct.jl")
include("ozaki/ifma.jl")
include("ozaki/sme.jl")
include("ozaki/slices.jl")
include("ozaki/int8.jl")
# wide: eight numbers at a time on the digits of WideFloats.jl
include("wide/fixed.jl")
include("wide/numbers.jl")
include("wide/ifma.jl")
include("wide/convert.jl")
include("wide/packed.jl")
# products: symmetric updates, general products, symmetric matrix operations
include("products/syrk.jl")
include("products/gemm.jl")
include("products/gemm_wide.jl")
include("products/gemm_wide_ifma.jl")
include("products/matmul.jl")
include("products/gemm_2m.jl")
include("products/gemm_2m_ifma.jl")
include("products/gemm_complex.jl")
include("products/matvec.jl")
include("products/structured.jl")
include("products/symmetric.jl")
include("products/symmetric_wide.jl")
# factor: triangular solves, Cholesky, LU, QR, inverse
include("factor/triangular_wide.jl")
include("factor/triangular_wide_ifma.jl")
include("factor/triangular.jl")
include("factor/cholesky.jl")
include("factor/cholesky_left.jl")
include("factor/cholesky_left_sme.jl")
include("factor/cholesky_left_wide.jl")
include("factor/cholesky_left_wide_ifma.jl")
include("factor/cholesky_ooc.jl")
include("factor/lu.jl")
include("factor/lu_complex.jl")
include("factor/lu_left_sme.jl")
include("factor/lu_left_wide.jl")
include("factor/lu_left_wide_ifma.jl")
include("factor/trsm_res.jl")
include("factor/qr.jl")
include("factor/qr_wide.jl")
include("factor/qr_left_sme.jl")
include("factor/qr_complex.jl")
include("factor/cholesky_complex.jl")
include("factor/inverse.jl")
include("factor/ldiv.jl")
include("factor/batch.jl")
include("factor/solve_refine.jl")
# sparse: elimination of many sparse matrices with nonzeros at the same places
include("sparse/plan.jl")
include("sparse/kernels.jl")
include("sparse/eliminate.jl")
include("sparse/solve.jl")
# eigen: eigensolvers
include("eigen/eigen_mt.jl")
include("eigen/lowest.jl")
include("eigen/refine.jl")
include("eigen/complex.jl")

# other number types: copied into BigFloat storage and back
include("numbertypes.jl")
@_products_and_factors WideFloat

include("precompile.jl")

export chol_lower!, chol_lower_persist!, chol_lower_ozaki!, llt_solve!, lt_solve!, ltri_solve!, trsm_lower_ozaki!, copy_leading!
export chol_lower_crt_left!, has_ifma, has_sme, cpu_features, chol_lower_ozaki_ooc!, spill!, spilled, release_pages!, evict!
export gemm_ozaki!, gemm_ozaki_batch!, gemm_ozaki1!, gemm_mt!, mul_ozaki, set_matmul!, matmul_method, matmul_time, lu_ozaki!, lu_solve!, trsm_lower_unit!, trsm_upper!, inv_ozaki, qr_ozaki!, qr_mulQ!, qr_Q, eigen_refine, svd_refine
export eigen_mt, eigen_proj, xtHx_mt
export lowest_eig_si, shifted_lower, shifted_lower!, add_lowrank_lower!
export SymPacked, WidePacked, PackedMatrix, sympacked_elbytes, symv!, diagonal_scale!, fresh, release_task_refs, set_bigfloat_entry!
export batch_map, lu_batch!, solve_refine
export SparseElimination, eliminate, eliminate!, eliminate_mod, elimination_primes, result_positions, SparseSolver, sparse_solve
export mpfr_ptr, mpfr_add!, mpfr_sub!, mpfr_mul!, mpfr_mul_si!, mpfr_mul_2si!, mpfr_set!, mpfr_powi!, mpfr_exp!, mpfr_div!,
       mpfr_neg!, mpfr_fma!, mpfr_sqrt!

end
