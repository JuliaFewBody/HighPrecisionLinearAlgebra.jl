# Changes

## Unreleased

**New**
- `solve_refine(A, B)` solves dense systems with an LU factorization in `Float64` and residuals in full precision; matrices too ill-conditioned for `Float64` are factored with `lu_ozaki!` instead.

## 0.1.7

**Wrong results corrected**
- `eigen` and `eigvals` of symmetric and Hermitian matrices, `eigen(A, B)`, `svd` and `svdvals` had only the accuracy of `Float64` if the elements were larger than about 1e154, and eigenvalues of symmetric matrices were wrong for elements around 1e-200. Matrices are now multiplied by a power of 2 first. `Float64x2` to `Float64x4` gave `NaN` already around 1e100 in small problems.

**Speed**
- `WideFloat`: eigenvalues and singular values are computed on the numbers themselves, without a copy in `BigFloat`, and `eigvals` of general real matrices uses the refinement from `Float64`. On one thread `eigvals` of a general 100 × 100 matrix is 8 to 12 times faster, `svdvals` 2 times, and 20 to 50 times for small matrices.
- `A \ B` with complex triangles is 7 to 12 times faster (n = 100 to 200). Transposed triangles and `B / A` with a triangle also use the fast solvers.
- WideFloats.jl 0.1.6, whose products use AVX-512 IFMA where the CPU has it: triangular solves with `Wide512` are 1.4 to 1.8 times faster.

**New**
- `eliminate(S, P; loss=true)` also returns about how many bits were lost by cancellation in the pivots of each point.

## 0.1.6

Everything since 0.1.5.

**WideFloats.jl**
- Matrices of `WideFloat` numbers are the main type now: products, Cholesky, LU, QR and triangular solves work on the numbers themselves, without a copy in `BigFloat`.
- `WidePacked`: symmetric matrices in packed storage, 3/8 of the memory of a dense matrix, in RAM or on disk.
- `@number_type T` turns on the functions of this package for other real number types.

**Complex matrices**
- Products, LU, QR, Cholesky, eigenvalues and singular values for `Complex` of `WideFloat`, `MultiFloat` and `BigFloat`.

**Sparse matrices and many matrices**
- `SparseElimination`, `SparseSolver`, `sparse_solve`: the order of all steps is found once and repeated for many matrices with the same nonzero positions, also on several threads.
- `batch_map`, `lu_batch!`, `gemm_ozaki_batch!`: many matrices at the same time.

**Speed**
- Products, Cholesky, LU and triangular solves use AVX-512 IFMA where the CPU has it, and all factorizations use many threads better.
- `eigen` and `svd` of matrices with clustered eigenvalues; `lowest_eig_si` moves its shift by itself.
- Shorter precompilation, in less memory.

**Requirements**
- MultiFloats.jl 3, WideFloats.jl. Julia 1.13 also works on CPUs without AVX-512 IFMA.

## 0.1.5

- `cholesky` of small matrices on Julia 1.12; systems other than macOS.

## 0.1.4

- The functions of LinearAlgebra: `*`, `\`, `lu`, `cholesky`, `qr`, `eigen`, `svd`.
- Left-looking factorizations, kernels for Apple SME, extension for CUDA.

## 0.1.3

- Left-looking Cholesky with residues, matrices on disk, `inv_ozaki`.

## 0.1.0

- First version: products, Cholesky, LU, QR, eigenvalues and singular values for `BigFloat` and `MultiFloat`.
