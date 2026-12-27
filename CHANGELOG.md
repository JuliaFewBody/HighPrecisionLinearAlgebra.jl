# Changes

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
